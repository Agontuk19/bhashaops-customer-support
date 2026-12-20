"""Runs the whole extractor pipeline unattended (meant for a Kaggle T4 notebook; also works locally with --smoke).

  python scripts/kaggle_run_extractor.py                 # full run
  python scripts/kaggle_run_extractor.py --smoke         # tiny end-to-end check of the plumbing (not a real result)

Stages (each is skipped if its output already exists, so a restarted session resumes):
  1. train the extractor on the 560-record train split for --epochs epochs, saving an adapter after every epoch
  2. evaluate each epoch's adapter on the 112 validation records; choose the best epoch BY VALIDATION exact match
     (ties go to the earlier epoch); the locked test set plays no part
  3. for each of the 4 folds: train on the other folds for the chosen number of epochs, predict the held-out fold
     -> out-of-fold extractor predictions for all 672 records (what the reply-data rebuild needs)
  4. pack the results into one zip to download
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
S = ROOT / "scripts"


def run(cmd):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([PY] + list(map(str, cmd)), check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", default="2e-4")
    ap.add_argument("--micro-batch", default="4", help="4 fits a T4; the local smoke test forces 1")
    ap.add_argument("--grad-accum", default="2")
    ap.add_argument("--eval-batch", default="16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    smoke = ["--limit", "8", "--max-steps", "1"] if a.smoke else []
    ev_limit = ["--limit", "4"] if a.smoke else []
    epochs = 1 if a.smoke else a.epochs
    folds = [0] if a.smoke else [0, 1, 2, 3]
    mb, ga, eb = ("1", "8", "4") if a.smoke else (a.micro_batch, a.grad_accum, a.eval_batch)
    suffix = "_smoke" if a.smoke else ""
    main_run = f"extractor_lora_v1{suffix}"
    adapters = ROOT / "data/adapters"
    outputs = ROOT / "data/sft/extractor_outputs"

    # 1. main training run
    if not (adapters / main_run / "config.json").exists():
        run([S / "train_lora.py", "--run-name", main_run, "--task", "extraction", "--epochs", epochs, "--lr", a.lr,
             "--micro-batch", mb, "--grad-accum", ga, *smoke])
    # 2. pick the epoch on validation
    scores = {}
    for e in range(1, epochs + 1):
        name = f"extractor_val_epoch{e}{suffix}"
        if not (outputs / name / "metrics_val.json").exists():
            run([S / "eval_adapter.py", "--adapter", adapters / main_run / f"adapter_epoch{e}", "--split", "val", "--run-name", name,
                 "--batch-size", eb, *ev_limit])
        scores[e] = json.loads((outputs / name / "metrics_val.json").read_text())["exact_match"]
    best = max(scores, key=lambda e: (scores[e], -e))
    sel = {"validation_exact_match_by_epoch": scores, "chosen_epoch": best, "rule": "highest validation exact match, ties to the earlier epoch"}
    (adapters / main_run / "epoch_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print("\nepoch selection:", sel, flush=True)
    # 3. out-of-fold predictions
    oof = f"extractor_oof_v1{suffix}"
    for k in folds:
        fold_run = f"extractor_fold{k}_v1{suffix}"
        if not (adapters / fold_run / "config.json").exists():
            run([S / "train_lora.py", "--run-name", fold_run, "--task", "extraction", "--fold", k, "--epochs", best, "--lr", a.lr,
                 "--micro-batch", mb, "--grad-accum", ga, *smoke])
        if not (outputs / oof / f"metrics_fold{k}.json").exists():
            run([S / "eval_adapter.py", "--adapter", adapters / fold_run / "adapter_last", "--fold", k, "--run-name", oof,
                 "--batch-size", eb, *ev_limit])
    # 4. pack
    pack = ROOT / f"extractor_results{suffix}"
    if pack.exists():
        shutil.rmtree(pack)
    (pack / "data/adapters").mkdir(parents=True)
    best_dir = adapters / main_run / f"adapter_epoch{best}"
    shutil.copytree(best_dir, pack / "data/adapters" / main_run / f"adapter_epoch{best}")
    for f in ("config.json", "train_log.jsonl", "epoch_selection.json"):
        shutil.copy(adapters / main_run / f, pack / "data/adapters" / main_run / f)
    for k in folds:
        d = pack / "data/adapters" / f"extractor_fold{k}_v1{suffix}"
        d.mkdir(parents=True)
        for f in ("config.json", "train_log.jsonl"):
            shutil.copy(adapters / f"extractor_fold{k}_v1{suffix}" / f, d / f)
    for name in [oof] + [f"extractor_val_epoch{e}{suffix}" for e in range(1, epochs + 1)]:
        shutil.copytree(outputs / name, pack / "data/sft/extractor_outputs" / name)
    shutil.make_archive(str(ROOT / f"extractor_results{suffix}"), "zip", pack)
    print(f"\nDONE. Download {ROOT / f'extractor_results{suffix}.zip'}", flush=True)


if __name__ == "__main__":
    main()
