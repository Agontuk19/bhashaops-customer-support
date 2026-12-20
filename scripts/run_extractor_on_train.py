"""Runs the Task 1 extractor (default: the untrained base model, prompt_v1) on the TRAIN messages only.

Output feeds scripts/build_rag_reply_data.py, which needs realistic extractor output (intent, search_query)
to decide which KB chunks to retrieve. The locked test files are never opened here.

  .venv/bin/python scripts/run_extractor_on_train.py --run-name extractor_baseline_train_v1
  .venv/bin/python scripts/run_extractor_on_train.py --run-name extractor_ft_train_v1 --adapter <path>   # later

Writes data/sft/extractor_outputs/<run-name>/predictions_extraction.jsonl and config.json (resumable).
Important: a fine-tuned extractor must NOT be run on the data it was trained on; use out-of-fold predictions then.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import run_eval as RE
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default=RE.DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-extraction", type=int, default=200)
    a = ap.parse_args()
    ext = V.load_jsonl(ROOT / "data/full/train_extraction_v1.jsonl")
    assert all(e["split"] == "train" for e in ext)
    out_dir = ROOT / "data/sft/extractor_outputs" / a.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    generate, info = RE.load_generator(a)
    cfg = {"run_name": a.run_name, "model": a.model, "adapter": a.adapter, "prompt_version": E.PROMPT_VERSION,
           "decoding": "greedy", "n_records": len(ext), "source": "data/full/train_extraction_v1.jsonl (messages only)",
           "source_sha256": E.sha256(ROOT / "data/full/train_extraction_v1.jsonl"), "runtime": info}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    RE.run_generation("extraction", ext, lambda e: E.extraction_messages(e["message"]), a.max_new_extraction, a,
                      generate, out_dir / "predictions_extraction.jsonl")
    print("done", out_dir)


if __name__ == "__main__":
    main()
