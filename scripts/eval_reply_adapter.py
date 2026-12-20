"""Generates and scores Task 2 replies on the 112 VALIDATION records, using the RAG prompts (retrieved context) exactly as stored.

  .venv/bin/python scripts/eval_reply_adapter.py --adapter <dir | none> --run-name reply_val_epoch1

Output: data/sft/reply_outputs/<run-name>/predictions_response.jsonl, metrics_val.json, scores_val.jsonl.
Scoring = the Step 1 rule-based scorer (language, unsupported numbers, working days, guarantees, abstain/handoff behaviour ...).
Never opens the locked test files. NOTE: the 'Extracted fields' block in these prompts holds gold values (disclosed limit).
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
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=RE.DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-response", type=int, default=768)
    a = ap.parse_args()
    a.adapter = None if a.adapter == "none" else a.adapter
    val = V.load_jsonl(ROOT / "data/sft/val_response_rag_chat_v1.jsonl")
    if a.limit:
        val = val[:a.limit]
    ext = {e["id"]: e for e in V.load_jsonl(ROOT / "data/full/train_extraction_v1.jsonl")}
    rsp = {r["extraction_id"]: r for r in V.load_jsonl(ROOT / "data/full/train_response_v1.jsonl")}
    kb = V.load_kb(ROOT / "data/kb_v1.json")
    out = ROOT / "data/sft/reply_outputs" / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    generate, info = RE.load_generator(a)
    preds = RE.run_generation("response", val, lambda r: r["messages"][:2], a.max_new_response, a, generate, out / "predictions_response.jsonl")
    ge = [ext[r["meta"]["source_id"]] for r in val]
    gr = [rsp[r["meta"]["source_id"]] for r in val]
    rows = E.score_response_batch(ge, gr, [preds[r["id"]]["output"] for r in val], kb)
    m = E.aggregate_response(ge, gr, rows)
    (out / "metrics_val.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "scores_val.jsonl", "w", encoding="utf-8") as f:
        for r, row in zip(val, rows):
            f.write(json.dumps({"id": r["id"], **{k: v for k, v in row.items()}}, ensure_ascii=False, default=str) + "\n")
    (out / "config.json").write_text(json.dumps({"run_name": a.run_name, "adapter": a.adapter, "base_model": a.model, "runtime": info,
                                                 "prompt_version": E.PROMPT_VERSION, "n": len(val)}, indent=1), encoding="utf-8")
    print(f"val n={m['n']} clean={m['clean']} behaviour_ok={m['behaviour_ok']} strict_pass={m['strict_pass']}", flush=True)


if __name__ == "__main__":
    main()
