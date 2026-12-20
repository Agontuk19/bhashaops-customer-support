"""The BhashaOps retrieval step as one callable: message (+ extracted fields) -> KB chunks for the reply prompt.

Pipeline (each stage optional, see RagPipeline arguments):
  1. query     : message, extracted search_query, or both joined
  2. dense     : Sentence-Transformers embeddings + FAISS, exact cosine over all 44 chunks
  3. intent    : keep only chunks that belong to the extracted intent's pool (pools learned from TRAIN-split gold chunks)
  4. top-k     : keep the k best of what is left
  5. KB-41 rule: a chunk quoting "working days" pulls in KB-41 (how working days are counted)

Demo (from the project root):
  .venv/bin/python scripts/rag_pipeline.py --message "amar order 5 din dhore ashe nai" --query "order not delivered" --intent delivery_delay
Build the pools (train split only; never the validation or test records):
  .venv/bin/python scripts/rag_pipeline.py --build-pools
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # torch + faiss OpenMP clash on macOS, see rag_lib.py

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rag_lib as R
import validate_dataset as V

ROOT = Path(__file__).resolve().parent.parent
POOLS_PATH = ROOT / "data/rag/intent_pools_v1.json"
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def build_pools(path=POOLS_PATH):
    """intent -> KB ids that appeared as gold chunks for that intent in the TRAIN split (560 records). Counts are stored too."""
    manifest = json.loads((ROOT / "data/sft/split_manifest_v1.json").read_text(encoding="utf-8"))["records"]
    ext = V.load_jsonl(ROOT / "data/full/train_extraction_v1.jsonl")
    pools = defaultdict(Counter)
    n = 0
    for e in ext:
        if manifest[e["id"]]["split"] != "train":
            continue
        n += 1
        for g in e["gold_kb_ids"]:
            pools[e["label"]["intent"]][g] += 1
    out = {"built_from": f"train split only ({n} records); validation and test never used",
           "pools": {k: dict(sorted(v.items())) for k, v in sorted(pools.items())}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


class RagPipeline:
    def __init__(self, model=DEFAULT_MODEL, query_mode="both", k=5, use_intent_pool=True, use_kb41_rule=True):
        self.kb = R.load_kb()
        self.retriever = R.BM25Retriever(self.kb) if model == "bm25" else R.DenseRetriever(model, self.kb)
        if model != "bm25":
            try:
                self.retriever.load()
            except Exception:
                self.retriever.build().save()
        self.query_mode, self.k, self.use_intent_pool, self.use_kb41_rule = query_mode, k, use_intent_pool, use_kb41_rule
        self.pools = None
        if use_intent_pool:
            if not POOLS_PATH.exists():
                build_pools()
            self.pools = {k_: set(v) for k_, v in json.loads(POOLS_PATH.read_text(encoding="utf-8"))["pools"].items()}

    def _query(self, message, search_query):
        sq = (search_query or "").strip()
        if self.query_mode == "message" or not sq:
            return message
        if self.query_mode == "query":
            return sq
        return message + " " + sq

    def retrieve_batch(self, items):
        """items: list of dicts with message, search_query (optional), intent (optional). Returns a list of KB-id lists."""
        queries = [self._query(it["message"], it.get("search_query")) for it in items]
        hits = []
        depth = len(self.kb)  # rank everything, filter afterwards
        for i in range(0, len(queries), 128):
            hits += self.retriever.search(queries[i:i + 128], k=depth)
        out = []
        for it, row in zip(items, hits):
            ids = [h[0] for h in row]
            pool = self.pools.get(it.get("intent")) if self.pools else None
            if pool:
                ids = [i for i in ids if i in pool]
            ids = ids[:self.k]
            if self.use_kb41_rule:
                ids = R.expand_ids(ids, self.kb)
            out.append(ids)
        return out

    def retrieve(self, message, search_query=None, intent=None):
        return self.retrieve_batch([{"message": message, "search_query": search_query, "intent": intent}])[0]

    def context(self, message, search_query=None, intent=None):
        """Context list in the format of the response prompt (eval_lib.response_messages)."""
        return R.build_context([(i, 0.0) for i in self.retrieve(message, search_query, intent)], self.kb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-pools", action="store_true")
    ap.add_argument("--message")
    ap.add_argument("--query")
    ap.add_argument("--intent")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-intent-pool", action="store_true")
    a = ap.parse_args()
    if a.build_pools:
        o = build_pools()
        print(o["built_from"], {k: len(v) for k, v in o["pools"].items()})
    if a.message:
        p = RagPipeline(k=a.k, use_intent_pool=not a.no_intent_pool)
        for c in p.context(a.message, a.query, a.intent):
            print(f"[{c['id']}] {c['title']}: {c['text']}")
