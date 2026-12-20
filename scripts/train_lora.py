"""LoRA fine-tuning of a chat model on the BhashaOps chat files (works for the extractor and, later, the reply model).

  .venv/bin/python scripts/train_lora.py --run-name extractor_lora_v1 --task extraction            # train split (560)
  .venv/bin/python scripts/train_lora.py --run-name extractor_fold0 --task extraction --fold 0      # one cross-validation fold

What happens:
  1. every record's chat is rendered with the model's chat template; only the ASSISTANT part is trained on
     (labels of the system + user part are -100, so the model is not graded on copying the instructions)
  2. the base model is frozen; small LoRA matrices are added to all attention and MLP projections and trained
  3. a plain loop: AdamW, linear warm-up then cosine decay, gradient accumulation, gradient checkpointing
  4. after every epoch the adapter is saved to <out>/adapter_epoch{n}, so the epoch can be chosen on VALIDATION data

Data protection: reads only data/sft/*_chat_v1.jsonl (train/val). The locked test files are not opened.
With --fold k the training set is the other folds' records (data/sft/folds_v1.json) and fold k is never seen.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E

ROOT = Path(__file__).resolve().parent.parent
SFT = ROOT / "data/sft"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_records(task, fold, split, train_file=None):
    if train_file:  # explicit training file (e.g. the RAG reply data); records carry meta.source_id
        return [json.loads(l) for l in Path(train_file).read_text(encoding="utf-8").splitlines()]
    rows = {}
    for s in ("train", "val"):
        for line in (SFT / f"{s}_{task}_chat_v1.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[r["meta"]["source_id"]] = r
    if fold is not None:
        folds = json.loads((SFT / "folds_v1.json").read_text(encoding="utf-8"))["folds"]
        keep = set(folds[str(fold)]["train_ids"])
        return [rows[i] for i in sorted(keep)]
    if split == "train":
        return [r for r in rows.values() if r["meta"]["split"] == "train"]
    return list(rows.values())  # "all": train + val (only for a final refit, never for model selection)


def tokenize(rec, tok, max_len):
    msgs = rec["messages"]
    prompt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False).rstrip("\n")
    assert full.startswith(prompt), "chat template: prompt is not a prefix of the full text"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    assert f_ids[:len(p_ids)] == p_ids, "token boundary problem between prompt and answer"
    if len(f_ids) > max_len:
        raise ValueError(f"{rec['id']} has {len(f_ids)} tokens > max_len {max_len}")
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    import torch
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k], lab[i, :k], att[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
    return ids, lab, att


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--task", choices=["extraction", "response"], default="extraction")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--train-file", default=None, help="explicit training jsonl in chat format (overrides --data/--fold)")
    ap.add_argument("--data", choices=["train", "all"], default="train")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N optimiser steps (smoke test)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training records (smoke test)")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = ROOT / "data/adapters" / a.run_name
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    recs = load_records(a.task, a.fold, a.data, a.train_file)
    if a.limit:
        recs = recs[:a.limit]
    data = [tokenize(r, tok, a.max_len) for r in recs]
    n_tok = sum(len(d["input_ids"]) for d in data)
    n_lab = sum(sum(1 for x in d["labels"] if x != -100) for d in data)
    print(f"{len(data)} records, {n_tok} tokens, {n_lab} trained (answer) tokens, device {device}", flush=True)

    use_cuda = device == "cuda"
    dtype = torch.float16 if use_cuda else torch.bfloat16     # T4 has no fast bf16; Apple GPU and CPU use bf16
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(device)
    except TypeError:  # older transformers versions call it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_train:,} ({100 * n_train / sum(p.numel() for p in model.parameters()):.2f}% of the model)", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / (a.micro_batch * a.grad_accum))
    total = steps_per_epoch * a.epochs if not a.max_steps else min(a.max_steps, steps_per_epoch * a.epochs)
    warm = max(1, int(a.warmup * total))
    lr_at = lambda s: a.lr * (s + 1) / warm if s < warm else a.lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None
    model.train()
    log = open(out / "train_log.jsonl", "w", encoding="utf-8")
    step, t0, rng = 0, time.time(), random.Random(a.seed)
    done = False
    for epoch in range(1, a.epochs + 1):
        order = list(range(len(data)))
        rng.shuffle(order)
        micro = [order[i:i + a.micro_batch] for i in range(0, len(order), a.micro_batch)]
        for g in range(0, len(micro), a.grad_accum):
            group = micro[g:g + a.grad_accum]
            n_ans = sum(sum(1 for x in data[i]["labels"] if x != -100) for mb in group for i in mb)
            loss_sum = 0.0
            for mb in group:
                ids, lab, att = collate([data[i] for i in mb], tok.pad_token_id)
                ids, lab, att = ids.to(device), lab.to(device), att.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
                    if ids.size(0) == 1:
                        # memory saver: the answer is the tail of the sequence, so only compute vocabulary scores for those positions
                        keep = int((lab[0] != -100).sum().item()) + 1
                        logits = model(input_ids=ids, attention_mask=att, logits_to_keep=keep).logits
                        tgt = lab[:, -(keep - 1):]
                        pred = logits[:, :-1]
                    else:
                        logits = model(input_ids=ids, attention_mask=att).logits
                        tgt, pred = lab[:, 1:], logits[:, :-1]
                # sum of per-token losses over this micro-batch, divided by the answer tokens of the whole optimiser step
                loss = torch.nn.functional.cross_entropy(pred.float().reshape(-1, pred.size(-1)), tgt.reshape(-1),
                                                         ignore_index=-100, reduction="sum") / n_ans
                (scaler.scale(loss) if scaler else loss).backward()
                loss_sum += loss.item()
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step)
            if scaler:
                scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "epoch": epoch, "loss": round(loss_sum, 4), "grad_norm": round(gnorm, 3), "lr": lr_at(step - 1),
                   "elapsed_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 5 == 0 or step == 1:
                print(rec, flush=True)
            if a.max_steps and step >= a.max_steps:
                done = True
                break
        model.save_pretrained(out / f"adapter_epoch{epoch}")
        if done:
            break
    model.save_pretrained(out / "adapter_last")
    (out / "config.json").write_text(json.dumps({
        "run_name": a.run_name, "task": a.task, "base_model": a.model, "fold": a.fold, "train_file": a.train_file, "data": a.data if a.fold is None else f"fold {a.fold} (train part)",
        "n_records": len(data), "n_tokens": n_tok, "n_answer_tokens": n_lab, "epochs": a.epochs, "steps": step, "lr": a.lr,
        "lora": {"r": a.rank, "alpha": a.alpha, "dropout": a.dropout, "targets": sorted(cfg.target_modules)}, "micro_batch": a.micro_batch,
        "grad_accum": a.grad_accum, "effective_batch": a.micro_batch * a.grad_accum, "max_len": a.max_len, "seed": a.seed, "device": device,
        "dtype": str(dtype), "torch": torch.__version__, "prompt_version": E.PROMPT_VERSION, "train_seconds": round(time.time() - t0, 1),
        "record_ids": [r["meta"]["source_id"] for r in recs]}, indent=1), encoding="utf-8")
    print("finished", out, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
