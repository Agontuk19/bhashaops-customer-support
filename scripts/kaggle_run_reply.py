"""Runs the Task 2 (reply) LoRA pipeline unattended on a Kaggle T4. Resumable; --smoke = tiny plumbing check.

  python scripts/kaggle_run_reply.py
Stages: (0) score the UNTRAINED base model on the 112 validation prompts (fair baseline with the same retrieved context);
(1) train on the 530 covered train records for 3 epochs (adapter per epoch); (2) score every epoch on validation and
choose the epoch with the highest strict_pass (ties to the earlier epoch); (3) zip the results. Locked test not used.
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "scripts"


def run(cmd):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable] + list(map(str, cmd)), check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", default="2e-4")
    ap.add_argument("--micro-batch", default="1")
    ap.add_argument("--grad-accum", default="8")
    ap.add_argument("--eval-batch", default="8")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sm = ["--limit", "8", "--max-steps", "1"] if a.smoke else []
    ev = ["--limit", "4"] if a.smoke else []
    ep, sfx = (1, "_smoke") if a.smoke else (a.epochs, "")
    run_name = f"reply_lora_v1{sfx}"
    ad, outs = ROOT / "data/adapters", ROOT / "data/sft/reply_outputs"
    if not (outs / f"reply_val_base{sfx}" / "metrics_val.json").exists():
        run([S / "eval_reply_adapter.py", "--adapter", "none", "--run-name", f"reply_val_base{sfx}", "--batch-size", a.eval_batch, *ev])
    if not (ad / run_name / "config.json").exists():
        run([S / "train_lora.py", "--run-name", run_name, "--task", "response", "--train-file", "data/sft/train_response_rag_covered_chat_v1.jsonl",
             "--epochs", ep, "--lr", a.lr, "--micro-batch", a.micro_batch, "--grad-accum", a.grad_accum, "--max-len", 2560, *sm])
    scores = {}
    for e in range(1, ep + 1):
        n = f"reply_val_epoch{e}{sfx}"
        if not (outs / n / "metrics_val.json").exists():
            run([S / "eval_reply_adapter.py", "--adapter", ad / run_name / f"adapter_epoch{e}", "--run-name", n, "--batch-size", a.eval_batch, *ev])
        scores[e] = json.loads((outs / n / "metrics_val.json").read_text())["strict_pass"]
    best = max(scores, key=lambda e: (scores[e], -e))
    sel = {"validation_strict_pass_by_epoch": scores, "chosen_epoch": best, "rule": "highest validation strict_pass, ties to the earlier epoch"}
    (ad / run_name / "epoch_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print("\nepoch selection:", sel, flush=True)
    pack = ROOT / f"reply_results{sfx}"
    shutil.rmtree(pack, ignore_errors=True)
    d = pack / "data/adapters" / run_name
    shutil.copytree(ad / run_name / f"adapter_epoch{best}", d / f"adapter_epoch{best}")
    for f in ("config.json", "train_log.jsonl", "epoch_selection.json"):
        shutil.copy(ad / run_name / f, d / f)
    for e in range(1, ep + 1):
        shutil.copytree(outs / f"reply_val_epoch{e}{sfx}", pack / "data/sft/reply_outputs" / f"reply_val_epoch{e}{sfx}")
    shutil.copytree(outs / f"reply_val_base{sfx}", pack / "data/sft/reply_outputs" / f"reply_val_base{sfx}")
    shutil.make_archive(str(ROOT / f"reply_results{sfx}"), "zip", pack)
    print(f"\nDONE. Download {ROOT / f'reply_results{sfx}.zip'}", flush=True)


if __name__ == "__main__":
    main()
