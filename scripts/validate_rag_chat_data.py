"""Independent validation of the RAG reply-training files (data/sft/*_response_rag_*_v1.jsonl).

  .venv/bin/python scripts/validate_rag_chat_data.py

Rebuilds everything from the SOURCE data, the Step 2 chat files and the extractor predictions (not from the builder's
output) and compares: prompts, contexts, replies, retrieval (re-run from message + extractor output only), coverage
flags, split membership and test separation. Writes data/sft/rag_data_validation_report_v1.md; exit code 1 on any failure.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_rag_reply_data as B
import eval_lib as E
import rag_lib as R
import rag_pipeline as P
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
FULL, SFT = ROOT / "data/full", ROOT / "data/sft"
checks, problems = [], []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    if not ok:
        problems.append(f"{name}: {detail}")


def main():
    man_doc = json.loads((SFT / "rag_context_manifest_v1.json").read_text(encoding="utf-8"))
    run = man_doc["extractor_run"]
    split_man = json.loads((SFT / "split_manifest_v1.json").read_text(encoding="utf-8"))["records"]
    kb = {c["id"]: c for c in R.load_kb()}
    src_ext = {e["id"]: e for e in V.load_jsonl(FULL / "train_extraction_v1.jsonl")}
    src_rsp = {r["extraction_id"]: r for r in V.load_jsonl(FULL / "train_response_v1.jsonl")}
    step2 = {}
    for s in ("train", "val"):
        for rec in V.load_jsonl(SFT / f"{s}_response_chat_v1.jsonl"):
            step2[rec["meta"]["source_id"]] = rec
    files = {n: V.load_jsonl(SFT / f"{n}_response_rag_chat_v1.jsonl") for n in ("train", "val")}
    covered = V.load_jsonl(SFT / "train_response_rag_covered_chat_v1.jsonl")
    uncovered = V.load_jsonl(SFT / "train_response_rag_uncovered_v1.jsonl")
    misses = V.load_jsonl(SFT / "rag_context_misses_v1.jsonl")
    preds = B.load_predictions(run)
    pools = json.loads(P.POOLS_PATH.read_text(encoding="utf-8"))["pools"]
    check("intent pools file unchanged since the build (sha256)", E.sha256(P.POOLS_PATH) == man_doc["intent_pools"]["sha256"])
    check("intent pools were built from the train split only", "validation and test never used" in man_doc["intent_pools"]["built_from"])

    pipe = P.RagPipeline(model=P.DEFAULT_MODEL, query_mode="both", k=44, use_intent_pool=True)
    bad = []
    all_recs = files["train"] + files["val"]
    for rec in all_recs:
        rid, m = rec["id"], rec["meta"]

        def fail(code, msg):
            bad.append((rid, code, msg))
        sid = m.get("source_id")
        if sid not in src_ext:
            fail("source", "unknown source id")
            continue
        e, r = src_ext[sid], src_rsp[sid]
        msgs = rec["messages"]
        if rid != r["id"] or [x.get("role") for x in msgs] != ["system", "user", "assistant"] or any(not str(x.get("content", "")).strip() for x in msgs):
            fail("structure", "id/roles/content wrong")
            continue
        ids = m["retrieved_kb_ids"]
        if not ids:
            fail("context", "empty context")
            continue
        if len(set(ids)) != len(ids) or any(i not in kb for i in ids):
            fail("context", "duplicate or unknown KB id")
            continue
        # prompt rebuilt from source + the recorded ids
        q = json.loads(json.dumps(r))
        q["input"]["context"] = [{"id": i, "title": kb[i]["title"], "text": kb[i]["text"]} for i in ids]
        expect = E.response_messages(q)
        if msgs[0] != expect[0] or msgs[1] != expect[1]:
            fail("prompt", "system/user message differs from the one rebuilt from source + KB")
        in_user = re.findall(r"^\[(KB-\d+)\] ", msgs[1]["content"], flags=re.M)
        if in_user != ids:
            fail("context", f"context ids in prompt {in_user} != recorded {ids}")
        # assistant unchanged
        if msgs[2]["content"] != r["reply"] or msgs[2]["content"] != step2[sid]["messages"][2]["content"]:
            fail("reply", "assistant reply differs from the gold reply / Step 2 file")
        # retrieval recomputed from message + extractor output only
        p = preds[sid]
        again, path = B.retrieve(pipe, e["message"], p, set(pools))
        if again != ids or path != m["retrieval_path"]:
            fail("retrieval", f"re-run gives {path} {again} != recorded {m['retrieval_path']} {ids}")
        valid = p["intent"] in pools
        if (m["retrieval_path"] == "intent_pool") != valid:
            fail("path", "retrieval_path inconsistent with the predicted intent")
        if m["retrieval_path"] == "whole_kb_fallback" and set(ids) != set(kb):
            fail("path", "fallback context is not the whole KB")
        if m["retrieval_path"] == "intent_pool" and not set(ids) <= set(pools[p["intent"]]) | {R.WORKING_DAYS_NOTE}:
            fail("path", "pool context contains chunks outside the pool")
        # flags re-derived
        gold, cites, s = set(e["gold_kb_ids"]), set(r["meta"]["cites_kb_ids"]), set(ids)
        if m["covers_gold"] != (gold <= s) or m["covers_cites"] != (cites <= s) or sorted(cites - s) != m["missing_cites"]:
            fail("flags", "coverage flags differ from recomputation")
        if m["split"] != split_man[sid]["split"] or m["review_status"] != "unreviewed":
            fail("meta", "split/review_status wrong")
        if m["language"] != e["label"]["language"] or m["intent"] != e["label"]["intent"]:
            fail("meta", "language/intent differ from source")
    check(f"all {len(all_recs)} records: roles, non-empty context, KB-only chunks, rebuilt prompt, unchanged gold reply, "
          "retrieval re-run from message + extractor output only, coverage flags", not bad,
          f"{len({b[0] for b in bad})} bad records, e.g. {bad[:3]}")

    ids_tr = {x["meta"]["source_id"] for x in files["train"]}
    ids_va = {x["meta"]["source_id"] for x in files["val"]}
    check("train/val membership equals the Step 2 split", ids_tr == {k for k, v in split_man.items() if v["split"] == "train"} and
          ids_va == {k for k, v in split_man.items() if v["split"] == "val"})
    check("train and val disjoint; together all 672 source records once", not (ids_tr & ids_va) and len(ids_tr | ids_va) == 672 == len(all_recs))
    cov_ids = {x["id"] for x in covered}
    unc_ids = {x["id"] for x in uncovered}
    check("covered + uncovered partition the train file exactly", not (cov_ids & unc_ids) and cov_ids | unc_ids == {x["id"] for x in files["train"]}
          and all(x["meta"]["covers_cites"] for x in covered) and not any(x["meta"]["covers_cites"] for x in uncovered))
    expected_misses = {x["id"] for x in all_recs if not (x["meta"]["covers_cites"] and x["meta"]["covers_gold"])}
    check("misses file lists exactly the records missing a cited or gold chunk", {x["id"] for x in misses} == expected_misses)
    lang = lambda recs: Counter(x["meta"]["language"] for x in recs)
    s2 = lambda n: Counter(x["meta"]["language"] for x in V.load_jsonl(SFT / f"{n}_response_chat_v1.jsonl"))
    check("language distribution identical to the Step 2 files", lang(files["train"]) == s2("train") and lang(files["val"]) == s2("val"),
          f"{dict(lang(files['train']))} vs {dict(s2('train'))}")
    check("extractor output covers all train ids and was produced from train messages only", set(preds) == set(src_ext))

    # test separation
    try:
        E.verify_locked([FULL / "test_extraction_v1.jsonl", FULL / "test_response_v1.jsonl"], FULL / "test_checksums.sha256")
        check("locked test files match recorded SHA-256", True)
    except RuntimeError as ex:
        check("locked test files match recorded SHA-256", False, str(ex))
    t_ext, t_rsp = V.load_jsonl(FULL / "test_extraction_v1.jsonl"), V.load_jsonl(FULL / "test_response_v1.jsonl")
    te_ids = {e["id"] for e in t_ext} | {r["id"] for r in t_rsp}
    all_text = "\n".join(x["messages"][1]["content"] for x in all_recs)
    check("no test id appears in any file", not (te_ids & ({x["id"] for x in all_recs} | {x["meta"]["source_id"] for x in all_recs})))
    check("no test customer message appears in any prompt", not any(e["message"] in all_text for e in t_ext))
    check("no test response prompt (message + context) appears in train/val files",
          not ({E.response_messages(r)[1]["content"] for r in t_rsp} & {x["messages"][1]["content"] for x in all_recs}))

    # report
    paths = Counter(x["meta"]["retrieval_path"] for x in all_recs)
    L = ["# RAG reply-data validation report v1", "", f"Context version `{man_doc['context_version']}`, extractor run `{run}`.", "",
         "## Counts", "", "| file | records |", "|---|---|",
         f"| train_response_rag_chat_v1.jsonl | {len(files['train'])} |", f"| val_response_rag_chat_v1.jsonl | {len(files['val'])} |",
         f"| train_response_rag_covered_chat_v1.jsonl | {len(covered)} |", f"| train_response_rag_uncovered_v1.jsonl | {len(uncovered)} |",
         f"| rag_context_misses_v1.jsonl | {len(misses)} |", "",
         f"Problem records: {len({b[0] for b in bad})}. Retrieval paths: " + ", ".join(f"{k} {v}" for k, v in paths.items()) + ".", "",
         "## Checks", "", "| check | result |", "|---|---|"]
    for n, ok, d in checks:
        L.append(f"| {n} | {'PASS' if ok else 'FAIL ' + d} |")
    L += ["", "## Result", "", "ALL CHECKS PASSED" if not problems else "FAILURES:\n" + "\n".join(f"- {p[:300]}" for p in problems), ""]
    (SFT / "rag_data_validation_report_v1.md").write_text("\n".join(L), encoding="utf-8")
    print(f"{sum(c[1] for c in checks)}/{len(checks)} checks passed")
    for p in problems:
        print("PROBLEM", p[:400])
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
