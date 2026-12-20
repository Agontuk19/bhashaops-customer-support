"""Retrieval building blocks for BhashaOps: KB loading, dense (Sentence Transformers + FAISS) and BM25 retrievers.

The knowledge base is already stored as small chunks (44 chunks, 10-42 words), so no further chunking is done:
one KB entry = one retrievable passage, text = "<title>. <text>".

Use from other scripts (inside .venv):
    from rag_lib import DenseRetriever, build_context
    r = DenseRetriever("intfloat/multilingual-e5-small"); r.build()
    hits = r.search(["amar order kothay?"], k=5)       # [[(kb_id, score), ...]]
    context = build_context(hits[0])                  # [{"id","title","text"}] as used in the response prompt
"""
import os

# torch and faiss each bundle an OpenMP runtime; on macOS loading both multi-threaded can segfault.
# One thread is plenty for a 44-chunk index. Must be set before torch/faiss are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_PATH = ROOT / "data/kb_v1.json"
INDEX_DIR = ROOT / "data/rag/indexes"

# Embedding models that need instruction prefixes (E5 family). Others use none.
PREFIXES = {"intfloat/multilingual-e5-small": ("query: ", "passage: "),
            "intfloat/multilingual-e5-base": ("query: ", "passage: "),
            "intfloat/multilingual-e5-large": ("query: ", "passage: ")}


def load_kb(path=KB_PATH):
    return json.load(open(path, encoding="utf-8"))


def passage_text(chunk):
    return f"{chunk['title']}. {chunk['text']}"


def slug(model_name):
    return re.sub(r"[^a-zA-Z0-9]+", "_", model_name).strip("_").lower()


WORKING_DAYS_NOTE = "KB-41"


def expand_ids(ids, kb=None):
    """Dependency rule: a chunk that quotes a time in working days needs the KB-41 note on how working days are counted.
    Returns the id list with KB-41 appended when any chunk's text mentions 'working day' (deterministic, KB-grounded)."""
    kb = {c["id"]: c for c in (kb or load_kb())}
    if WORKING_DAYS_NOTE not in ids and any(re.search(r"working day", kb[i]["text"], re.I) for i in ids):
        return list(ids) + [WORKING_DAYS_NOTE]
    return list(ids)


def build_context(hits, kb=None):
    """Turns [(kb_id, score), ...] into the context list used by eval_lib.response_messages (id, title, text)."""
    kb = {c["id"]: c for c in (kb or load_kb())}
    return [{"id": i, "title": kb[i]["title"], "text": kb[i]["text"]} for i, _ in hits]


class DenseRetriever:
    """Sentence-Transformers embeddings + a FAISS inner-product index (cosine, since vectors are normalised)."""

    def __init__(self, model_name, kb=None):
        self.model_name = model_name
        self.kb = kb or load_kb()
        self.ids = [c["id"] for c in self.kb]
        self.qp, self.pp = PREFIXES.get(model_name, ("", ""))
        self.model = None
        self.index = None

    def _model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name, device="cpu")
        return self.model

    def build(self):
        import faiss
        vecs = self._model().encode([self.pp + passage_text(c) for c in self.kb], normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False).astype("float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        return self

    def save(self, directory=None):
        import faiss
        d = Path(directory or INDEX_DIR / slug(self.model_name))
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        (d / "meta.json").write_text(json.dumps({"model": self.model_name, "kb_ids": self.ids, "dim": self.index.d,
                                                 "query_prefix": self.qp, "passage_prefix": self.pp,
                                                 "index_type": "IndexFlatIP (exact cosine)"}, indent=1), encoding="utf-8")
        return d

    def load(self, directory=None):
        import faiss
        d = Path(directory or INDEX_DIR / slug(self.model_name))
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        assert meta["model"] == self.model_name and meta["kb_ids"] == self.ids, "index does not match this KB/model; rebuild"
        self.index = faiss.read_index(str(d / "index.faiss"))
        return self

    def search(self, queries, k=5):
        q = self._model().encode([self.qp + x for x in queries], normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False, batch_size=64).astype("float32")
        scores, idx = self.index.search(q, k)
        return [[(self.ids[j], float(s)) for j, s in zip(row_i, row_s)] for row_i, row_s in zip(idx, scores)]


def _tok(s):
    return [w for w in re.split(r"[^\w\u0980-\u09FF]+", s.lower()) if w]


class BM25Retriever:
    """Plain keyword baseline (no dependencies). Expected to be weak on Bangla/Banglish queries against an English KB."""
    name = "bm25"

    def __init__(self, kb=None, k1=1.5, b=0.75):
        self.kb = kb or load_kb()
        self.ids = [c["id"] for c in self.kb]
        self.docs = [_tok(passage_text(c)) for c in self.kb]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, queries, k=5):
        out = []
        for q in queries:
            qt = _tok(q)
            sc = []
            for i, d in enumerate(self.docs):
                s = 0.0
                for w in qt:
                    if w in self.tf[i]:
                        f = self.tf[i][w]
                        s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
                sc.append(s)
            order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))[:k]
            out.append([(self.ids[i], sc[i]) for i in order])
        return out
