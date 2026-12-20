"""End-to-end test of the FULL pipeline on the locked test set (run once):
   message -> trained extractor output (already generated) -> retrieval from PREDICTED intent/search_query -> reply model.

  .venv/bin/python scripts/run_pipeline_test.py --run-name pipeline_v1_test --adapter data/adapters/reply_lora_v1/adapter_epoch2

No gold information enters any prompt: the 'Extracted fields' block holds the extractor's PREDICTED language/intent/entities
(training used gold fields, a disclosed train/inference gap). Resumable. Test files are only read; checksums verified before and after.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import rag_lib as R
import rag_pipeline as P
import run_eval as RE
import validate_dataset as V
import build_rag_reply_data as B

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data/full"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--extractor-preds", default="data/eval/extractor_lora_v1_epoch1_test/predictions_extraction.jsonl")
    ap.add_argument("--model", default=RE.DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-response", type=int, default=768)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = ROOT / "data/eval" / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    lock = FULL / "test_checksums.sha256"
    files = [FULL / "test_extraction_v1.jsonl", FULL / "test_response_v1.jsonl"]
    sha_before = E.verify_locked(files, lock)
    ext, rsp = V.load_jsonl(files[0]), V.load_jsonl(files[1])
    by_rsp = {r["extraction_id"]: r for r in rsp}
    if a.limit:
        ext = ext[:a.limit]
    kb = V.load_kb(ROOT / "data/kb_v1.json")
    preds = {json.loads(l)["id"]: json.loads(l)["output"] for l in Path(a.extractor_preds).read_text(encoding="utf-8").splitlines()}
    assert {e["id"] for e in ext} <= set(preds), "extractor predictions missing for some test ids"
    valid_intents = set(json.loads(P.POOLS_PATH.read_text(encoding="utf-8"))["pools"])
    pipe = P.RagPipeline(model=P.DEFAULT_MODEL, query_mode="both", k=44, use_intent_pool=True)

    items, meta = [], {}
    for e in ext:
        obj = E.parse_json_output(preds[e["id"]]) or {}
        intent = obj.get("intent") if isinstance(obj.get("intent"), str) else None
        sq = obj.get("search_query") if isinstance(obj.get("search_query"), str) and obj["search_query"].strip() else None
        ids, path = B.retrieve(pipe, e["message"], {"intent": intent, "search_query": sq}, valid_intents)
        r = json.loads(json.dumps(by_rsp[e["id"]]))
        r["input"]["context"] = R.build_context([(i, 0.0) for i in ids], pipe.kb)
        ents = obj.get("entities") if isinstance(obj.get("entities"), dict) else {}
        r["input"]["language"] = obj.get("language")
        r["input"]["intent"] = intent
        r["input"]["entities"] = {k: ents.get(k) for k in E.ENT_KEYS}
        gold, cites = set(e["gold_kb_ids"]), set(r["meta"]["cites_kb_ids"])
        meta[e["id"]] = {"path": path, "ids": ids, "covers_gold": gold <= set(ids), "covers_cites": cites <= set(ids),
                         "intent_correct": intent == e["label"]["intent"]}
        # a gold reply may legitimately equal a KB sentence (replies are built from KB text), so check everything EXCEPT the KB context block
        u = E.response_messages(r)[1]["content"]
        assert r["reply"] not in u.split("Knowledge-base context:")[0] and r["reply"] not in E.RESPONSE_SYSTEM, "gold reply leaked into the prompt"
        items.append({"id": e["id"], "rsp": r})
    (out / "retrieval.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    generate, info = RE.load_generator(a)
    gen = RE.run_generation("response", items, lambda it: E.response_messages(it["rsp"]), a.max_new_response, a, generate,
                            out / "predictions_response.jsonl")
    gr = [by_rsp[e["id"]] for e in ext]
    rows = E.score_response_batch(ext, gr, [gen[e["id"]]["output"] for e in ext], kb)
    m = E.aggregate_response(ext, gr, rows)
    cov = {"cites_covered": sum(v["covers_cites"] for v in meta.values()) / len(meta),
           "intent_correct": sum(v["intent_correct"] for v in meta.values()) / len(meta),
           "whole_kb_fallback": sum(v["path"] != "intent_pool" for v in meta.values())}
    split = {}
    for name, cond in (("context_covers_cites", True), ("context_missing_cites", False)):
        sel = [r for e, r in zip(ext, rows) if meta[e["id"]]["covers_cites"] == cond]
        split[name] = {"n": len(sel), "strict_pass": round(sum(float(r["strict_pass"]) for r in sel) / max(1, len(sel)), 4)}
    (out / "metrics.json").write_text(json.dumps({"response": m, "retrieval": cov, "by_context_coverage": split}, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "scores_response.jsonl", "w", encoding="utf-8") as f:
        for e, r in zip(ext, rows):
            f.write(json.dumps({"id": e["id"], **r}, ensure_ascii=False, default=str) + "\n")
    (out / "config.json").write_text(json.dumps({"run_name": a.run_name, "adapter": a.adapter, "extractor_preds": a.extractor_preds, "runtime": info,
        "max_new_response": a.max_new_response, "batch_size": a.batch_size, "test_sha256": sha_before, "prompt_version": E.PROMPT_VERSION}, indent=1), encoding="utf-8")
    assert E.verify_locked(files, lock) == sha_before
    print("RESULT", json.dumps({k: m[k] for k in ("n", "clean", "behaviour_ok", "strict_pass", "strict_pass_ci95")}), cov, split, flush=True)


if __name__ == "__main__":
    main()
