"""Generates and scores extractor outputs for held-out TRAIN-side records (validation split or a cross-validation fold).

  .venv/bin/python scripts/eval_adapter.py --adapter data/adapters/extractor_lora_v1/adapter_epoch2 --split val --run-name extractor_val_epoch2
  .venv/bin/python scripts/eval_adapter.py --adapter <fold adapter> --fold 0 --run-name extractor_oof_v1     # appends fold 0's held-out records

Output: data/sft/extractor_outputs/<run-name>/predictions_extraction.jsonl ({id, output}; the format that
build_rag_reply_data.py reads), metrics_<tag>.json for this call and metrics.json over everything in the file.
Never opens the locked test files (test evaluation goes through run_eval.py --adapter, once, at the end).
--adapter none evaluates the untrained base model on the same records.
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
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--split", choices=["val"], default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=RE.DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-extraction", type=int, default=200)
    a = ap.parse_args()
    assert (a.split is None) != (a.fold is None), "give exactly one of --split val / --fold K"
    a.adapter = None if a.adapter == "none" else a.adapter

    gold = {e["id"]: e for e in V.load_jsonl(ROOT / "data/full/train_extraction_v1.jsonl")}
    if a.fold is not None:
        ids = json.loads((ROOT / "data/sft/folds_v1.json").read_text(encoding="utf-8"))["folds"][str(a.fold)]["heldout_ids"]
        tag = f"fold{a.fold}"
    else:
        man = json.loads((ROOT / "data/sft/split_manifest_v1.json").read_text(encoding="utf-8"))["records"]
        ids = sorted(i for i, r in man.items() if r["split"] == "val")
        tag = "val"
    if a.limit:
        ids = ids[:a.limit]
    items = [gold[i] for i in ids]
    out_dir = ROOT / "data/sft/extractor_outputs" / a.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    generate, info = RE.load_generator(a)
    preds = RE.run_generation("extraction", items, lambda e: E.extraction_messages(e["message"]), a.max_new_extraction, a,
                              generate, out_dir / "predictions_extraction.jsonl")

    def metrics_for(id_list):
        recs = [gold[i] for i in id_list]
        rows = [E.score_extraction_one(e, preds[e["id"]]["output"]) for e in recs]
        return E.aggregate_extraction(recs, rows)

    (out_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics_for(ids), indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics_for(sorted(preds)), indent=1, ensure_ascii=False), encoding="utf-8")
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"run_name": a.run_name, "base_model": a.model, "calls": []}
    cfg["calls"].append({"tag": tag, "adapter": a.adapter, "n": len(ids), "runtime": info, "prompt_version": E.PROMPT_VERSION})
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    m = json.loads((out_dir / f"metrics_{tag}.json").read_text())
    print(f"{tag}: n={m['n']} json_valid={m['json_valid']} intent={m['intent_ok']} language={m['language_ok']} "
          f"entities={m['entities_ok']} exact={m['exact_match']}", flush=True)


if __name__ == "__main__":
    main()
