# RAG design and retrieval results (Step 3)

Goal: given a customer message, pick the KB chunks the reply prompt should contain, instead of handing the model the answer-key chunks (the "oracle" context used in Steps 1 and 2).

## What was built

| file | role |
|---|---|
| `scripts/rag_lib.py` | KB loading, `DenseRetriever` (Sentence Transformers + FAISS exact cosine index), `BM25Retriever` (keyword baseline), the KB-41 rule, `build_context` |
| `scripts/rag_pipeline.py` | `RagPipeline`: query -> dense ranking -> optional intent pool -> top-k -> KB-41 rule; also builds the intent pools |
| `scripts/eval_retrieval.py` | retriever comparison on train records (4 retrievers x 3 query types) |
| `scripts/eval_rag_pipeline.py` | comparison of complete designs on validation (112) and, once, on the locked test set |
| `data/rag/indexes/<model>/` | saved FAISS indexes (44 vectors each) |
| `data/rag/intent_pools_v1.json` | intent -> KB chunk pool, built from the 560 **train-split** records only |
| `data/rag/results/` | `select_v1*` (retriever choice), `pipeline_val_v1`, `pipeline_test_v1` (metrics, summary, retrieved ids per record) |

No chunking was done: the KB already has 44 short chunks (10-42 words, 1,609 tokens in total), each one passage ("title. text").

## How it works, in short

1. Each chunk is turned into a vector (embedding) by a Sentence-Transformers model, and the vectors are stored in a FAISS index.
2. The query (customer message, optionally plus the extractor's English `search_query`) is embedded the same way. FAISS returns the chunks with the highest cosine similarity.
3. Two optional steps sit on top: keep only chunks in the **intent pool** (the chunks that have been needed for that intent in the training data), and the **KB-41 rule** (if a retrieved chunk talks about "working days", also add KB-41, which explains how working days are counted).

## Decisions and the evidence for them

**Embedder: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.** Chosen on the 672 train records (retrieval has no training, so using them does not touch the test set). Four retrievers x three query types were compared (`select_v1*`). With the KB-41 rule and `search_query` available, MiniLM was best (recall@5 0.74-0.75 for the "query" and "message + query" inputs, against 0.68-0.71 for multilingual-e5-small/base and 0.71-0.73 for BM25). For the message alone, e5-base was better (recall@5 0.55 against 0.50), so if the extractor fails, MiniLM is the weaker fallback. BM25 is the baseline: it only works when the query is already clean English.

**KB-41 rule.** Chunk KB-41 ("how working days are counted") is a gold chunk in about a third of records (228 of 672), but no customer ever asks about it, so semantic search missed it 227 times. The rule adds it whenever a retrieved chunk mentions working days. It is deterministic and uses only KB text. It raised recall@5 by 8-10 points on every retriever.

**Intent pool.** Plain top-k retrieval still misses at least one needed chunk in about half of the records. Restricting the search to the chunks seen for the (extracted) intent removes most of the misses, because needed supporting chunks (delivery windows, how to request a return) are about the intent but not about the words in the question. Pools were built from the 560 train-split records only and checked on the 112 held-out validation records.

## Results (locked test set, n = 168, one run, nothing tuned afterwards; validation numbers were consistent)

"Oracle" = the gold `search_query` and gold intent (what a perfect extractor would give). "Message-only" = no extractor output. "Predicted" = output of the Step 1 baseline extractor (which is weak: 68% intent accuracy).

| design | all gold chunks present | all cited chunks present | avg chunks | avg tokens |
|---|---|---|---|---|
| dense k5 + KB-41 rule, oracle | 0.51 | 0.54 | 5.6 | 210 |
| dense k8 + KB-41 rule, oracle | 0.63 | 0.65 | 8.9 | 339 |
| intent pool + dense k5 + rule, oracle | 0.74 | 0.77 | 5.2 | 190 |
| **intent pool, all chunks (ordered by similarity), oracle** | **1.00** | **1.00** | 7.9 | 286 |
| dense k5 + rule, message-only | 0.30 | 0.32 | 5.5 | 204 |
| dense k8 + rule, message-only | 0.36 | 0.38 | 8.7 | 327 |
| dense k5 + rule, baseline-predicted | 0.39 | 0.41 | 5.6 | 207 |
| intent pool + dense k5 + rule, baseline-predicted | 0.51 | 0.53 | 5.1 | 183 |
| whole KB in the prompt | 1.00 | 1.00 | 44 | 1,609 |

Share of gold chunks found (recall) is higher than "all present"; see `data/rag/results/pipeline_test_v1/summary.md`. Message-only retrieval is especially weak for Bangla messages (all gold present: 0.13 at k=5).

## Honest reading of these numbers

1. **The 100% is partly by construction.** Intent pools are the chunks that the same 56 synthetic scenarios need. The test set uses new phrasings of those scenarios, so the pool is guaranteed to cover them. The 100% says nothing about new question types; for those, a pool would have to be written by hand or the dense retriever relied on.
2. **Everything depends on the extractor.** With perfect inputs the pool design is perfect; with the weak baseline extractor it drops to 51% all-gold-present. A fine-tuned extractor should close most of that gap, but this is a prediction, not a measurement. The retrieval must be re-measured with the fine-tuned model's outputs.
3. **The whole KB is also an option.** At 1,609 tokens it removes retrieval errors but makes each prompt about 3x longer than the oracle prompt, and the model gets no practice at ignoring irrelevant chunks. Not chosen, but it is a legitimate fallback if retrieval turns out to be the weak link.
4. **Precision is low by design.** Only about a quarter to two-fifths of the chunks in the context are needed (precision 0.23-0.42 for the retrieval designs); the rest is extra context the model must learn to ignore. The reply data has distractor chunks too, so this is not new, but it is different from the oracle prompts the model was baselined on.
5. **The reply model has not seen retrieved contexts.** Step 2's training data uses oracle contexts (gold chunks plus a distractor). Training on those and serving retrieved contexts is a mismatch, so Step 4 should train on contexts produced by this pipeline. That is not done yet.
6. **Dense ordering is not measured.** The pool design returns chunks sorted by similarity, but whether this order helps the reply model is untested.

## Recommendation for the next step (needs your decision)

Use the **intent pool with dense ordering** (all pool chunks, ~8 chunks, ~290 tokens) as the context for the response model, with plain dense k=8 + KB-41 rule as the fallback when the extracted intent is invalid. Rebuild the response training data with these contexts. Alternatives: whole KB (simplest, longest) or pure dense k=8 (no dependence on the intent, but only 63% all-gold-present even with oracle input).

Reproduce: `.venv/bin/python scripts/rag_pipeline.py --build-pools`, then `scripts/eval_retrieval.py` and `scripts/eval_rag_pipeline.py --set val|test` (see their docstrings). The scripts set `OMP_NUM_THREADS=1` themselves: torch and FAISS together can crash on macOS otherwise.
