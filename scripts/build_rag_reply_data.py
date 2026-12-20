"""Step 4: rebuilds the Task 2 (reply) chat data with RETRIEVED contexts instead of ideal ones.

  .venv/bin/python scripts/build_rag_reply_data.py --extractor-run extractor_baseline_train_v1

Per training record:
  1. take the customer message and the EXTRACTOR's output (predicted intent, predicted search_query); gold intent,
     gold search_query and gold_kb_ids are never given to retrieval (they are used only afterwards, to measure coverage)
  2. predicted intent valid  -> path "intent_pool": all chunks of that intent's pool, ordered by embedding similarity
                                (query = message + predicted search_query, message alone if the query is unusable)
     intent invalid / retrieval fails -> path "whole_kb_fallback": all 44 chunks, ordered by similarity
  3. the KB-41 rule from rag_pipeline is applied as before
  4. the reply prompt is built with eval_lib.response_messages (same prompt as Steps 1-2) with this context;
     the assistant text is the unchanged gold reply

Writes to data/sft/ (new, versioned names; Step 2 files are untouched):
  train_response_rag_chat_v1.jsonl / val_response_rag_chat_v1.jsonl      every record (560 / 112), each flagged
  train_response_rag_covered_chat_v1.jsonl                               train records whose context holds every cited chunk
  train_response_rag_uncovered_v1.jsonl                                  the rest (kept, not dropped; same format)
  rag_context_misses_v1.jsonl                                            every record missing a cited or gold chunk
  rag_context_manifest_v1.json, rag_coverage_report_v1.md
The "extracted fields" block of the prompt keeps the GOLD fields (as in Step 2); see docs/rag_training_data.md for why.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import rag_lib as R
import rag_pipeline as P
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
FULL, SFT = ROOT / "data/full", ROOT / "data/sft"
CONTEXT_VERSION = "rag_ctx_v1"
LANGS = ["bn", "en", "banglish"]


def load_predictions(run):
    path = SFT / "extractor_outputs" / run / "predictions_extraction.jsonl"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        obj = E.parse_json_output(r["output"]) or {}
        intent = obj.get("intent") if isinstance(obj.get("intent"), str) else None
        sq = obj.get("search_query") if isinstance(obj.get("search_query"), str) and obj["search_query"].strip() else None
        out[r["id"]] = {"intent": intent, "search_query": sq, "parsed": bool(obj)}
    return out


def retrieve(pipe, message, pred, valid_intents):
    """Returns (ids, path). Never receives gold information."""
    intent = pred["intent"] if pred["intent"] in valid_intents else None
    path = "intent_pool" if intent else "whole_kb_fallback"
    try:
        ids = pipe.retrieve(message, pred["search_query"], intent)
        if not ids:
            raise RuntimeError("empty retrieval")
    except Exception:
        ids, path = [c["id"] for c in pipe.kb], "whole_kb_fallback"
    return ids, path


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor-run", required=True)
    a = ap.parse_args()
    manifest = json.loads((SFT / "split_manifest_v1.json").read_text(encoding="utf-8"))["records"]
    pools_doc = json.loads(P.POOLS_PATH.read_text(encoding="utf-8"))
    valid_intents = set(pools_doc["pools"])
    pred = load_predictions(a.extractor_run)
    ext = V.load_jsonl(FULL / "train_extraction_v1.jsonl")
    rsp = {r["extraction_id"]: r for r in V.load_jsonl(FULL / "train_response_v1.jsonl")}
    assert set(pred) == {e["id"] for e in ext}, "extractor output does not cover every train record"
    pipe = P.RagPipeline(model=P.DEFAULT_MODEL, query_mode="both", k=44, use_intent_pool=True)
    kb = {c["id"]: c for c in pipe.kb}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    ctx_tokens = lambda ids: len(tok("\n\n".join(f"[{i}] {kb[i]['title']}\n{kb[i]['text']}" for i in ids))["input_ids"])

    rows = []
    for e in ext:
        r = rsp[e["id"]]
        p = pred[e["id"]]
        ids, path = retrieve(pipe, e["message"], p, valid_intents)
        ctx = R.build_context([(i, 0.0) for i in ids], pipe.kb)
        new_rsp = json.loads(json.dumps(r))
        new_rsp["input"]["context"] = ctx
        msgs = E.response_messages(new_rsp) + [{"role": "assistant", "content": r["reply"]}]
        gold, cites = set(e["gold_kb_ids"]), set(r["meta"]["cites_kb_ids"])
        s = set(ids)
        split = manifest[e["id"]]["split"]
        meta = {"source_id": e["id"], "source_extraction_id": e["id"], "source_file": "train_response_v1.jsonl", "split": split,
                "task": "response", "language": e["label"]["language"], "intent": e["label"]["intent"],
                "difficulty": e["meta"]["difficulty"], "case_type": e["meta"]["case_type"], "needs_support": e["meta"]["needs_support"],
                "reply_type": r["meta"]["reply_type"], "gold_kb_ids": e["gold_kb_ids"], "cites_kb_ids": r["meta"]["cites_kb_ids"],
                "retrieval_path": path, "retrieved_kb_ids": ids, "extra_context_ids": [i for i in ids if i not in gold],
                "predicted_intent": p["intent"], "predicted_intent_valid": p["intent"] in valid_intents,
                "intent_correct": p["intent"] == e["label"]["intent"], "predicted_search_query": p["search_query"],
                "covers_gold": gold <= s, "covers_cites": cites <= s, "missing_cites": sorted(cites - s), "missing_gold": sorted(gold - s),
                "context_tokens": ctx_tokens(ids), "prompt_tokens": len(tok(tok.apply_chat_template(msgs, tokenize=False))["input_ids"]),
                "context_version": CONTEXT_VERSION, "extractor_run": a.extractor_run, "prompt_version": E.PROMPT_VERSION,
                "format_version": "chat_v1", "review_status": "unreviewed"}
        rows.append({"id": r["id"], "messages": msgs, "meta": meta})

    def write(name, recs):
        with open(SFT / name, "w", encoding="utf-8") as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    tr = [x for x in rows if x["meta"]["split"] == "train"]
    va = [x for x in rows if x["meta"]["split"] == "val"]
    write("train_response_rag_chat_v1.jsonl", tr)
    write("val_response_rag_chat_v1.jsonl", va)
    write("train_response_rag_covered_chat_v1.jsonl", [x for x in tr if x["meta"]["covers_cites"]])
    write("train_response_rag_uncovered_v1.jsonl", [x for x in tr if not x["meta"]["covers_cites"]])
    misses = [x for x in rows if not (x["meta"]["covers_cites"] and x["meta"]["covers_gold"])]
    msg_of = {e["id"]: e["message"] for e in ext}
    with open(SFT / "rag_context_misses_v1.jsonl", "w", encoding="utf-8") as f:
        for x in misses:
            m = x["meta"]
            f.write(json.dumps({"id": x["id"], "split": m["split"], "language": m["language"], "gold_intent": m["intent"],
                                "predicted_intent": m["predicted_intent"], "retrieval_path": m["retrieval_path"],
                                "missing_cites": m["missing_cites"], "missing_gold": m["missing_gold"], "message": msg_of[m["source_id"]]},
                               ensure_ascii=False) + "\n")
    (SFT / "rag_context_manifest_v1.json").write_text(json.dumps({
        "context_version": CONTEXT_VERSION, "extractor_run": a.extractor_run, "retriever": P.DEFAULT_MODEL, "query_mode": "message + predicted search_query",
        "ordering": "embedding similarity", "intent_pools": {"file": str(P.POOLS_PATH.relative_to(ROOT)), "sha256": E.sha256(P.POOLS_PATH),
                                                         "built_from": pools_doc["built_from"]},
        "counts": {"train": len(tr), "val": len(va), "train_covered": sum(x["meta"]["covers_cites"] for x in tr),
                   "misses_file": len(misses)}}, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ coverage report
    def cov(group):
        n = len(group)
        if not n:
            return None
        cit = [x for x in group if x["meta"]["cites_kb_ids"]]
        return {"n": n,
                "gold_recall": sum(len(set(x["meta"]["gold_kb_ids"]) & set(x["meta"]["retrieved_kb_ids"])) / len(x["meta"]["gold_kb_ids"]) for x in group) / n,
                "all_gold": sum(x["meta"]["covers_gold"] for x in group) / n,
                "all_cites": (sum(x["meta"]["covers_cites"] for x in cit) / len(cit)) if cit else None,
                "avg_chunks": sum(len(x["meta"]["retrieved_kb_ids"]) for x in group) / n,
                "ctx_tokens": sum(x["meta"]["context_tokens"] for x in group) / n,
                "prompt_tokens": sum(x["meta"]["prompt_tokens"] for x in group) / n}

    def row(name, g):
        c = cov(g)
        return (f"| {name} | {c['n']} | {c['gold_recall']:.3f} | {c['all_gold']:.3f} | {('%.3f' % c['all_cites']) if c['all_cites'] is not None else 'n/a (no cited chunks)'} | {c['avg_chunks']:.1f} | "
                f"{c['ctx_tokens']:.0f} | {c['prompt_tokens']:.0f} |") if c else f"| {name} | 0 | | | | | | |"

    head = ["| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |",
            "|---|---|---|---|---|---|---|---|"]
    by = lambda key, rs=rows: {k: [x for x in rs if key(x) == k] for k in sorted({key(x) for x in rs}, key=str)}
    n_pool = sum(x["meta"]["retrieval_path"] == "intent_pool" for x in rows)
    intent_acc = sum(x["meta"]["intent_correct"] for x in rows) / len(rows)
    ptk = sorted(x["meta"]["prompt_tokens"] for x in rows)
    L = ["# RAG reply-data coverage report v1", "",
         f"Context version `{CONTEXT_VERSION}`; extractor output from run `{a.extractor_run}` (see the extractor run's config; prompt_v1); "
         f"retriever `{P.DEFAULT_MODEL}`; intent pools built from the 560-record train split only.", "",
         "## Processed", "",
         f"- Records processed: {len(rows)} (train {len(tr)}, validation {len(va)}). Test records processed: 0.",
         f"- Intent-pool retrieval: {n_pool} ({pct(n_pool, len(rows))}). Whole-KB fallback: {len(rows) - n_pool} ({pct(len(rows) - n_pool, len(rows))}).",
         f"- Extractor intent accuracy on these records: {intent_acc:.3f} (valid intent: {pct(sum(x['meta']['predicted_intent_valid'] for x in rows), len(rows))}).",
         f"- Average context: {sum(x['meta']['context_tokens'] for x in rows) / len(rows):.0f} tokens, "
         f"{sum(len(x['meta']['retrieved_kb_ids']) for x in rows) / len(rows):.1f} chunks. Full prompt tokens: median {ptk[len(ptk) // 2]}, p95 {ptk[int(len(ptk) * .95)]}, max {ptk[-1]}.",
         "", "## Coverage of the chunks the reply needs", "",
         "'Gold' = all chunks retrieval should return; 'cited' = the chunks the gold reply actually relies on. Gold information is used only here, for measurement.", ""]
    L += head + [row("ALL", rows), row("train split (pools built from these: in-sample, optimistic)", tr), row("validation split (honest estimate)", va)]
    for title, key in (("By language", lambda x: x["meta"]["language"]), ("By retrieval path", lambda x: x["meta"]["retrieval_path"]),
                       ("By gold intent", lambda x: x["meta"]["intent"]), ("By reply type", lambda x: x["meta"]["reply_type"]),
                       ("By whether the extractor's intent was right", lambda x: "intent correct" if x["meta"]["intent_correct"] else "intent wrong/invalid")):
        L += ["", f"### {title}", ""] + head
        for k, g in by(key).items():
            L.append(row(k, g))
    L += ["", "### Validation split by language (honest estimate)", ""] + head
    for k, g in by(lambda x: x["meta"]["language"], va).items():
        L.append(row(k, g))
    # why chunks are missing
    wrong = [x for x in rows if not x["meta"]["covers_cites"]]
    why = Counter("wrong or invalid intent" if not x["meta"]["intent_correct"] else "right intent, chunk not in pool" for x in wrong)
    missed = Counter(c for x in wrong for c in x["meta"]["missing_cites"])
    L += ["", "## Where cited chunks are missing", "",
          f"- Records whose context lacks at least one cited chunk: {len(wrong)} of {len(rows)} ({pct(len(wrong), len(rows))}); "
          f"train {sum(1 for x in wrong if x['meta']['split'] == 'train')} of {len(tr)}, validation {sum(1 for x in wrong if x['meta']['split'] == 'val')} of {len(va)}.",
          "- Cause: " + ", ".join(f"{k} {v}" for k, v in why.items()) + ".",
          "- Most often missing cited chunks: " + ", ".join(f"{k} ({v})" for k, v in missed.most_common(8)) + ".",
          f"- Full list: `data/sft/rag_context_misses_v1.jsonl` ({len(misses)} records, includes records missing only non-cited gold chunks).", "",
          "Examples (first 8 records with a missing cited chunk):", "", "| id | lang | gold intent | predicted intent | path | missing cited | message |", "|---|---|---|---|---|---|---|"]
    for x in wrong[:8]:
        m = x["meta"]
        L.append(f"| {x['id']} | {m['language']} | {m['intent']} | {m['predicted_intent']} | {m['retrieval_path']} | {', '.join(m['missing_cites'])} | {msg_of[m['source_id']][:70].replace('|', '/')} |")
    L += ["", "## Files", "",
          f"- `train_response_rag_chat_v1.jsonl` ({len(tr)}), `val_response_rag_chat_v1.jsonl` ({len(va)}): all records, each with coverage flags.",
          f"- `train_response_rag_covered_chat_v1.jsonl` ({sum(x['meta']['covers_cites'] for x in tr)}): train records whose context contains every cited chunk.",
          f"- `train_response_rag_uncovered_v1.jsonl` ({sum(not x['meta']['covers_cites'] for x in tr)}): the other train records, kept for inspection, not dropped.", ""]
    (SFT / "rag_coverage_report_v1.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
