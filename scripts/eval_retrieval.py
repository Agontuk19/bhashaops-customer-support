"""Retrieval evaluation: does the retriever return the KB chunks a reply needs?

Selection runs on the TRAIN records (train + validation, 672). Nothing is trained in retrieval, so using them
is safe, and the locked test set stays untouched. The test set is scored only with --final, for one chosen
retriever, after its checksum is verified.

  .venv/bin/python scripts/eval_retrieval.py --retrievers bm25 intfloat/multilingual-e5-small --out data/rag/results/select_v1
  .venv/bin/python scripts/eval_retrieval.py --final --retrievers <chosen> --modes message both --k 5 --out data/rag/results/final_test_v1

Query modes (what is searched):
  message : the raw customer message (what is available even if extraction fails)
  query   : the gold English search_query from the label (an upper bound; the extractor must produce it)
  both    : message + " " + search_query
  pred    : search_query predicted by a model run (needs --pred-run; test only; shows the realistic extractor effect)
Targets: gold_kb_ids (all chunks retrieval should return) and cites_kb_ids (the chunks the reply relies on).
KB-41 (how working days are counted) is a supporting chunk in about a third of records and is reported separately.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # see rag_lib.py (torch + faiss OpenMP clash on macOS)

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_lib as E
import rag_lib as R
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data/full"
KS = [1, 3, 5, 8]
TOPN = 10


def load_set(final, pred_run=None):
    if final:
        E.verify_locked([FULL / "test_extraction_v1.jsonl", FULL / "test_response_v1.jsonl"], FULL / "test_checksums.sha256")
        ext, rsp = V.load_jsonl(FULL / "test_extraction_v1.jsonl"), V.load_jsonl(FULL / "test_response_v1.jsonl")
    else:
        ext, rsp = V.load_jsonl(FULL / "train_extraction_v1.jsonl"), V.load_jsonl(FULL / "train_response_v1.jsonl")
    recs = []
    pred = {}
    if pred_run:
        for line in (ROOT / "data/eval" / pred_run / "predictions_extraction.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            obj = E.parse_json_output(r["output"]) or {}
            pred[r["id"]] = obj.get("search_query") if isinstance(obj.get("search_query"), str) else ""
    for e, r in zip(ext, rsp):
        recs.append({"id": e["id"], "message": e["message"], "query": e["label"]["search_query"], "pred": pred.get(e["id"], ""),
                     "gold": e["gold_kb_ids"], "cites": r["meta"]["cites_kb_ids"], "language": e["label"]["language"],
                     "intent": e["label"]["intent"], "case_type": e["meta"]["case_type"]})
    return recs


def make_queries(recs, mode):
    if mode == "message":
        return [r["message"] for r in recs]
    if mode == "query":
        return [r["query"] for r in recs]
    if mode == "both":
        return [r["message"] + " " + r["query"] for r in recs]
    if mode == "pred":
        return [r["pred"] or r["message"] for r in recs]
    raise ValueError(mode)


def score(recs, ranked, expand=False):
    """ranked[i] = list of kb ids, best first."""
    def agg(idx):
        n = len(idx)
        out = {"n": n}
        for k in KS:
            top = [set(R.expand_ids(ranked[i][:k]) if expand else ranked[i][:k]) for i in idx]
            rec_g = [len(top[j] & set(recs[i]["gold"])) / len(recs[i]["gold"]) for j, i in enumerate(idx)]
            full_g = [set(recs[i]["gold"]) <= top[j] for j, i in enumerate(idx)]
            hit = [bool(top[j] & set(recs[i]["gold"])) for j, i in enumerate(idx)]
            cit = [(len(top[j] & set(recs[i]["cites"])) / len(recs[i]["cites"]), set(recs[i]["cites"]) <= top[j])
                   for j, i in enumerate(idx) if recs[i]["cites"]]
            core = [recs[i]["gold"] for i in idx]
            core_rec = [len(top[j] & (set(recs[i]["gold"]) - {"KB-41"})) / len(set(recs[i]["gold"]) - {"KB-41"})
                        for j, i in enumerate(idx) if set(recs[i]["gold"]) - {"KB-41"}]
            out[f"recall@{k}"] = round(sum(rec_g) / n, 4)
            out[f"full_gold@{k}"] = round(sum(full_g) / n, 4)
            out[f"hit@{k}"] = round(sum(hit) / n, 4)
            out[f"cites_recall@{k}"] = round(sum(c[0] for c in cit) / len(cit), 4)
            out[f"cites_full@{k}"] = round(sum(c[1] for c in cit) / len(cit), 4)
            out[f"recall_excl_KB41@{k}"] = round(sum(core_rec) / len(core_rec), 4)
        rr = []
        for i in idx:
            pos = [r for r, c in enumerate(ranked[i][:TOPN], 1) if c in recs[i]["gold"]]
            rr.append(1 / pos[0] if pos else 0)
        out["mrr"] = round(sum(rr) / n, 4)
        return out

    res = {"overall": agg(range(len(recs)))}
    for key in ("language", "intent", "case_type"):
        groups = defaultdict(list)
        for i, r in enumerate(recs):
            groups[r[key]].append(i)
        res[f"by_{key}"] = {g: agg(ix) for g, ix in sorted(groups.items())}
    # which chunks get missed most at the chosen depth
    miss = defaultdict(int)
    for i, r in enumerate(recs):
        for g in r["gold"]:
            if g not in (R.expand_ids(ranked[i][:5]) if expand else ranked[i][:5]):
                miss[g] += 1
    res["most_missed_at_5"] = sorted(miss.items(), key=lambda x: -x[1])[:10]
    return res


def get_retriever(name):
    if name == "bm25":
        return R.BM25Retriever()
    r = R.DenseRetriever(name)
    try:
        r.load()
    except Exception:
        r.build()
        r.save()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrievers", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["message", "query", "both"])
    ap.add_argument("--final", action="store_true", help="score the locked test set (use once, for the chosen retriever)")
    ap.add_argument("--expand", action="store_true", help="apply the KB-41 working-days dependency rule after retrieval")
    ap.add_argument("--pred-run", default=None)
    ap.add_argument("--k", type=int, default=5, help="only used to label the summary")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    recs = load_set(args.final, args.pred_run)
    out = {"set": "test (locked)" if args.final else "train (train+val, 672)", "n": len(recs), "expand_kb41_rule": args.expand, "results": {}}
    rankings = {}
    for name in args.retrievers:
        ret = get_retriever(name)
        for mode in args.modes:
            qs = make_queries(recs, mode)
            hits = []
            for i in range(0, len(qs), 128):
                hits += ret.search(qs[i:i + 128], k=TOPN)
            ranked = [[h[0] for h in row] for row in hits]
            out["results"][f"{name} | {mode}"] = score(recs, ranked, args.expand)
            rankings[f"{name} | {mode}"] = [{"id": r["id"], "top": row} for r, row in zip(recs, ranked)]
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "metrics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(outdir / "rankings.jsonl", "w", encoding="utf-8") as f:
        for key, rows in rankings.items():
            for row in rows:
                f.write(json.dumps({"config": key, **row}, ensure_ascii=False) + "\n")
    cols = ["recall@1", "recall@3", "recall@5", "recall@8", "full_gold@5", "hit@5", "cites_recall@5", "cites_full@5", "recall_excl_KB41@5", "mrr"]
    L = [f"# Retrieval results ({out['set']}, n={len(recs)}, KB-41 rule: {'on' if args.expand else 'off'})", "", "| retriever | query | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for key, v in out["results"].items():
        n, m = key.split(" | ")
        L.append(f"| {n} | {m} | " + " | ".join(str(v["overall"][c]) for c in cols) + " |")
    (outdir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
