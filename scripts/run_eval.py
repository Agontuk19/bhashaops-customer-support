"""Evaluates a model (base, or base + LoRA adapter later) on the locked BhashaOps test set.

Examples (from the project root, inside .venv):
  .venv/bin/python scripts/run_eval.py --run-name baseline_base_v1
  .venv/bin/python scripts/run_eval.py --run-name baseline_base_v1 --score-only      # re-score saved predictions
  .venv/bin/python scripts/run_eval.py --run-name ft_v1 --adapter path/to/lora       # later, same prompts

Outputs go to data/eval/<run-name>/: config.json, predictions_*.jsonl, metrics.json, metrics_report.md.
The test files are only ever read. Their SHA-256 is checked against data/full/test_checksums.sha256
before generation and again after scoring; a mismatch aborts the run.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
TEST_EXT = ROOT / "data/full/test_extraction_v1.jsonl"
TEST_RSP = ROOT / "data/full/test_response_v1.jsonl"
TRAIN_EXT = ROOT / "data/full/train_extraction_v1.jsonl"
LOCK = ROOT / "data/full/test_checksums.sha256"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def _snapshot_commit(model_id):
    """Hugging Face revision hash of the cached weights (the snapshot folder name)."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:
        return None


def load_generator(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = {"auto": torch.float32 if device == "cpu" else torch.float16, "float16": torch.float16,
             "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    torch.manual_seed(args.seed)
    info = {"device": device, "dtype": str(dtype), "torch": torch.__version__,
            "model_commit": getattr(model.config, "_commit_hash", None) or _snapshot_commit(args.model)}
    import transformers
    info["transformers"] = transformers.__version__

    def generate(batches_of_messages, max_new_tokens):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batches_of_messages]
        enc = tok(texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
        res = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [r.strip() for r in res], enc["input_ids"].shape[1]

    return generate, info


def run_generation(task, items, build, max_new, args, generate, out_path):
    """Generates for every item; resumes from out_path if it exists. Prompts are sorted by length for batching."""
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    todo = [it for it in items if it["id"] not in done]
    prompts = {it["id"]: build(it) for it in todo}
    order = sorted(todo, key=lambda it: len(json.dumps(prompts[it["id"]], ensure_ascii=False)))
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(order), args.batch_size):
            chunk = order[i:i + args.batch_size]
            outs, plen = generate([prompts[it["id"]] for it in chunk], max_new)
            for it, o in zip(chunk, outs):
                rec = {"id": it["id"], "output": o}
                done[it["id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{task}] {min(i + args.batch_size, len(order))}/{len(order)}  prompt_len={plen}  {time.time() - t0:.0f}s", flush=True)
    return done


def md_rate(d, keys):
    return " | ".join(f"{d[k]}" for k in keys)


def write_report(path, cfg, m):
    L = [f"# Evaluation report: {cfg['run_name']}", "",
         f"Model: `{cfg['model']}`" + (f" + adapter `{cfg['adapter']}`" if cfg.get("adapter") else " (no adapter, base model)"),
         f"Prompts: {cfg['prompt_version']} (zero-shot). Metrics: {cfg['metrics_version']}. Decoding: greedy, "
         f"max_new_tokens extraction {cfg['max_new_tokens']['extraction']}, response {cfg['max_new_tokens']['response']}.",
         f"Test files (locked, unchanged): " + ", ".join(f"{k} `{v[:12]}`" for k, v in cfg["test_sha256"].items()), ""]
    if "extraction" in m:
        x = m["extraction"]
        L += ["## Task 1: extraction", "", f"n = {x['n']}", "",
              "| metric | value |", "|---|---|",
              f"| JSON valid | {x['json_valid']} |", f"| schema valid | {x['schema_valid']} |",
              f"| language accuracy | {x['language_ok']} |", f"| intent accuracy | {x['intent_ok']} (95% CI {x['intent_ok_ci95']}) |",
              f"| intent macro-F1 | {x['intent_macro_f1']} |", f"| all entities exact | {x['entities_ok']} |",
              f"| **full exact match** (language + intent + 4 entities) | **{x['exact_match']}** (95% CI {x['exact_match_ci95']}) |",
              f"| entity micro-F1 (non-null values) | {x['entity_micro_f1']} |",
              f"| search_query token-F1 | {x['search_query_token_f1']} |", f"| search_query leaks an ID/number | {x['search_query_leaks_entity']} |", "",
              "Per-entity accuracy (null counts as correct when gold is null): " + ", ".join(f"{k} {v}" for k, v in x["entity_accuracy"].items()), "",
              "| entity | TP | FP | FN | precision | recall | F1 |", "|---|---|---|---|---|---|---|"]
        for k, v in x["entity_prf"].items():
            L.append(f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']} | {v['recall']} | {v['f1']} |")
        for name in ("by_language", "by_intent", "by_difficulty", "by_case_type"):
            L += ["", f"**{name}**", "", "| group | n | json valid | intent | entities | exact |", "|---|---|---|---|---|---|"]
            for g, v in x[name].items():
                L.append(f"| {g} | {v['n']} | {v['json_valid']} | {v['intent_ok']} | {v['entities_ok']} | {v['exact_match']} |")
        L += ["", "Top intent confusions: " + "; ".join(f"{c['gold']}->{c['pred']} x{c['n']}" for c in x["top_intent_confusions"]), ""]
    if "response" in m:
        y = m["response"]
        L += ["## Task 2: reply generation (oracle retrieval: context = gold chunks + distractor)", "", f"n = {y['n']}", "",
              "| metric | value |", "|---|---|",
              f"| **strict pass** (rule-clean and right behaviour for its reply type) | **{y['strict_pass']}** (95% CI {y['strict_pass_ci95']}) |",
              f"| rule-clean (no violation of KB-grounding rules) | {y['clean']} (95% CI {y['clean_ci95']}) |",
              f"| behaviour correct for gold reply type | {y['behaviour_ok']} |",
              f"| exact match vs gold reply | {y['exact_match']} |",
              f"| token-F1 vs gold reply | {y['token_f1_vs_gold']} |", f"| ROUGE-L vs gold reply | {y['rouge_l_vs_gold']} |",
              f"| key-number recall (n={y['fact_recall_numbers']['n']}) | {y['fact_recall_numbers']['mean']} |",
              f"| distractor-number leak rate (n={y['distractor_number_leak_rate']['n']}) | {y['distractor_number_leak_rate']['rate']} |",
              f"| support mentioned, gold = handoff | {y['support_mention_rate_on_handoff_gold']} |",
              f"| support mentioned, gold = not handoff (informational) | {y['support_mention_rate_on_non_handoff_gold']} |",
              f"| length ratio vs gold | {y['length_ratio_vs_gold']} |", "",
              "Rule violation rate (share of replies with at least one hit): " + ", ".join(f"{k} {v}" for k, v in y["rule_violation_rate"].items()), "",
              "| gold reply type | n | behaviour ok | rule-clean | strict pass |", "|---|---|---|---|---|"]
        for k, v in y["behaviour_by_gold_reply_type"].items():
            L.append(f"| {k} | {v['n']} | {v['behaviour_ok']} | {v['clean']} | {v['strict_pass']} |")
        for name in ("by_language", "by_intent", "by_difficulty"):
            L += ["", f"**{name}**", "", "| group | n | clean | behaviour | strict | token-F1 |", "|---|---|---|---|---|---|"]
            for g, v in y[name].items():
                L.append(f"| {g} | {v['n']} | {v['clean']} | {v['behaviour_ok']} | {v['strict_pass']} | {v['token_f1']} |")
        L.append("")
    L += ["See `docs/evaluation_methodology.md` for definitions and limitations.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tasks", nargs="+", default=["extraction", "response"], choices=["extraction", "response"])
    ap.add_argument("--limit", type=int, default=None, help="first N test records only (smoke test; results are not a baseline)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--max-new-extraction", type=int, default=200)
    ap.add_argument("--max-new-response", type=int, default=256)
    args = ap.parse_args()

    out_dir = ROOT / "data/eval" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    kb = V.load_kb()

    # 1. lock check before anything else
    sha_before = E.verify_locked([TEST_EXT, TEST_RSP], LOCK)
    ext = V.load_jsonl(TEST_EXT)
    rsp = V.load_jsonl(TEST_RSP)
    assert len(ext) == len(rsp) and all(e["split"] == "test" for e in ext)
    if args.limit:
        ext, rsp = ext[:args.limit], rsp[:args.limit]
    # leakage guards: no test message or id appears in train; prompts contain no gold labels/replies
    train_msgs = {e["message"].lower() for e in V.load_jsonl(TRAIN_EXT)}
    overlap = sum(1 for e in ext if e["message"].lower() in train_msgs)
    assert overlap == 0, f"{overlap} test messages also appear in train"
    for e in ext[:20]:
        assert E.extraction_messages(e["message"])[1]["content"] == f"Customer message:\n{e['message']}"
    for r in rsp[:20]:
        flat = json.dumps(E.response_messages(r), ensure_ascii=False)
        assert r["reply"] not in flat, "gold reply leaked into the response prompt"

    cfg = {"run_name": args.run_name, "model": args.model, "adapter": args.adapter, "prompt_version": E.PROMPT_VERSION,
           "metrics_version": E.METRICS_VERSION, "decoding": "greedy (do_sample=False)", "batch_size": args.batch_size,
           "max_new_tokens": {"extraction": args.max_new_extraction, "response": args.max_new_response},
           "seed": args.seed, "tasks": args.tasks, "limit": args.limit, "n_records": len(ext),
           "test_sha256": sha_before, "train_test_message_overlap": overlap,
           "python": platform.python_version(), "platform": platform.platform(),
           "extraction_system_prompt": E.EXTRACT_SYSTEM, "response_system_prompt": E.RESPONSE_SYSTEM}

    # 2. generation
    preds = {}
    if args.score_only:
        info = json.loads((out_dir / "config.json").read_text())["runtime"] if (out_dir / "config.json").exists() else {}
    else:
        generate, info = load_generator(args)
        print("runtime:", info, flush=True)
    cfg["runtime"] = info
    for task in args.tasks:
        path = out_dir / f"predictions_{task}.jsonl"
        if args.score_only:
            preds[task] = {json.loads(l)["id"]: json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()}
            continue
        if task == "extraction":
            preds[task] = run_generation(task, ext, lambda e: E.extraction_messages(e["message"]), args.max_new_extraction, args, generate, path)
        else:
            by_ext = {r["extraction_id"]: r for r in rsp}
            items = [{"id": e["id"], "rsp": by_ext[e["id"]]} for e in ext]
            preds[task] = run_generation(task, items, lambda it: E.response_messages(it["rsp"]), args.max_new_response, args, generate, path)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. scoring
    metrics = {}
    if "extraction" in args.tasks:
        rows = [E.score_extraction_one(e, preds["extraction"][e["id"]]["output"]) for e in ext]
        metrics["extraction"] = E.aggregate_extraction(ext, rows)
        with open(out_dir / "scores_extraction.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if "response" in args.tasks:
        replies = [preds["response"][e["id"]]["output"] for e in ext]
        rows = E.score_response_batch(ext, rsp, replies, kb)
        metrics["response"] = E.aggregate_response(ext, rsp, rows)
        with open(out_dir / "scores_response.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out_dir / "metrics_report.md", cfg, metrics)

    # 4. lock check after
    sha_after = E.verify_locked([TEST_EXT, TEST_RSP], LOCK)
    assert sha_after == sha_before
    print("test files unchanged; wrote", out_dir)


if __name__ == "__main__":
    main()
