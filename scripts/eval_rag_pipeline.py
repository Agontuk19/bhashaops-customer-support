"""Compares complete retrieval designs on a set of records (final context = what the reply prompt would receive).

  .venv/bin/python scripts/eval_rag_pipeline.py --set val  --out data/rag/results/pipeline_val_v1
  .venv/bin/python scripts/eval_rag_pipeline.py --set test --configs <names> --out data/rag/results/pipeline_test_v1   # once, final

--set val  : the 112 validation records (intent pools are built from the train split only, so this is a fair check).
--set test : the locked test set, checksum verified; also shows the realistic case where search_query and intent come
             from the Step 1 baseline extractor's predictions (--pred-run), falling back to the message when invalid.
Input modes: "oracle" = gold search_query and gold intent (upper bound, what a perfect extractor gives);
             "message-only" = no extractor output at all (no intent routing possible); "predicted" = baseline extractor output.
Reported per design: recall of gold chunks, share of records with ALL gold chunks present, same for cited chunks,
average number of chunks and tokens in the context (Qwen tokenizer, for sizing only).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import rag_lib as R
import rag_pipeline as P
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data/full"
MODEL = P.DEFAULT_MODEL

# name -> (pipeline kwargs, input mode)
CONFIGS = {
    "dense k5 +rule / oracle": (dict(k=5, use_intent_pool=False), "oracle"),
    "dense k8 +rule / oracle": (dict(k=8, use_intent_pool=False), "oracle"),
    "intent-pool + dense k5 +rule / oracle": (dict(k=5, use_intent_pool=True), "oracle"),
    "intent-pool all (no k cut) / oracle": (dict(k=44, use_intent_pool=True), "oracle"),
    "dense k5 +rule / message-only": (dict(k=5, use_intent_pool=False, query_mode="message"), "message"),
    "dense k8 +rule / message-only": (dict(k=8, use_intent_pool=False, query_mode="message"), "message"),
    "dense k5 +rule / predicted": (dict(k=5, use_intent_pool=False), "predicted"),
    "dense k8 +rule / predicted": (dict(k=8, use_intent_pool=False), "predicted"),
    "intent-pool + dense k5 +rule / predicted": (dict(k=5, use_intent_pool=True), "predicted"),
    "whole KB (44 chunks)": (dict(k=44, use_intent_pool=False), "oracle"),
}


def load(setname, pred_run):
    if setname == "test":
        E.verify_locked([FULL / "test_extraction_v1.jsonl", FULL / "test_response_v1.jsonl"], FULL / "test_checksums.sha256")
        ext, rsp = V.load_jsonl(FULL / "test_extraction_v1.jsonl"), V.load_jsonl(FULL / "test_response_v1.jsonl")
    else:
        man = json.loads((ROOT / "data/sft/split_manifest_v1.json").read_text(encoding="utf-8"))["records"]
        ext = [e for e in V.load_jsonl(FULL / "train_extraction_v1.jsonl") if man[e["id"]]["split"] == "val"]
        ids = {e["id"] for e in ext}
        rsp = [r for r in V.load_jsonl(FULL / "train_response_v1.jsonl") if r["extraction_id"] in ids]
    pred = {}
    if pred_run and setname == "test":
        for line in (ROOT / "data/eval" / pred_run / "predictions_extraction.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            o = E.parse_json_output(r["output"]) or {}
            intent = o.get("intent") if o.get("intent") in V.INTENTS else None
            sq = o.get("search_query") if isinstance(o.get("search_query"), str) else None
            pred[r["id"]] = (sq, intent)
    return ext, rsp, pred


def items_for(ext, mode, pred):
    out = []
    for e in ext:
        if mode == "oracle":
            out.append({"message": e["message"], "search_query": e["label"]["search_query"], "intent": e["label"]["intent"]})
        elif mode == "message":
            out.append({"message": e["message"], "search_query": None, "intent": None})
        else:
            sq, intent = pred.get(e["id"], (None, None))
            out.append({"message": e["message"], "search_query": sq, "intent": intent})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["val", "test"], default="val")
    ap.add_argument("--configs", nargs="*", default=None, help="names from CONFIGS (default: all valid for the set)")
    ap.add_argument("--pred-run", default="baseline_base_v1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ext, rsp, pred = load(a.set, a.pred_run)
    names = a.configs or [n for n, (_, m) in CONFIGS.items() if a.set == "test" or m != "predicted"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    kb = {c["id"]: c for c in R.load_kb()}
    ntok = lambda ids: len(tok("\n\n".join(f"[{i}] {kb[i]['title']}\n{kb[i]['text']}" for i in ids))["input_ids"])
    results, rows_out = {}, []
    for name in names:
        kw, mode = CONFIGS[name]
        pipe = P.RagPipeline(model=MODEL, **kw)
        got = pipe.retrieve_batch(items_for(ext, mode, pred))
        m = defaultdict(list)
        for e, r, ids in zip(ext, rsp, got):
            g, c, s = set(e["gold_kb_ids"]), set(r["meta"]["cites_kb_ids"]), set(ids)
            m["recall_gold"].append(len(g & s) / len(g))
            m["all_gold_present"].append(g <= s)
            if c:
                m["recall_cites"].append(len(c & s) / len(c))
                m["all_cites_present"].append(c <= s)
            m["precision"].append(len(g & s) / max(1, len(s)))
            m["chunks"].append(len(s))
            m["tokens"].append(ntok(ids))
            lang = e["label"]["language"]
            m[f"lang:{lang}:all_gold_present"].append(g <= s)
            rows_out.append({"config": name, "id": e["id"], "retrieved": ids, "gold": e["gold_kb_ids"], "cites": r["meta"]["cites_kb_ids"]})
        results[name] = {k: round(sum(map(float, v)) / len(v), 4) for k, v in m.items()}
        results[name]["n"] = len(ext)
    outdir = ROOT / a.out
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "metrics.json").write_text(json.dumps({"set": a.set, "model": MODEL, "results": results}, indent=1), encoding="utf-8")
    with open(outdir / "retrieved.jsonl", "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    L = [f"# Retrieval design comparison ({a.set}, n={len(ext)}, embedder `{MODEL}`)", "",
         "| design | gold recall | all gold present | cites recall | all cites present | precision | avg chunks | avg tokens |", "|---|---|---|---|---|---|---|---|"]
    for n, r in results.items():
        L.append(f"| {n} | {r['recall_gold']} | {r['all_gold_present']} | {r['recall_cites']} | {r['all_cites_present']} | {r['precision']} | {r['chunks']:.1f} | {r['tokens']:.0f} |")
    L += ["", "By language, share of records with ALL gold chunks present:", "", "| design | bn | en | banglish |", "|---|---|---|---|"]
    for n, r in results.items():
        L.append(f"| {n} | {r.get('lang:bn:all_gold_present')} | {r.get('lang:en:all_gold_present')} | {r.get('lang:banglish:all_gold_present')} |")
    (outdir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
