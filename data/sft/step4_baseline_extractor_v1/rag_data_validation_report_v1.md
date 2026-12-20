# RAG reply-data validation report v1

Context version `rag_ctx_v1`, extractor run `extractor_baseline_train_v1`.

## Counts

| file | records |
|---|---|
| train_response_rag_chat_v1.jsonl | 560 |
| val_response_rag_chat_v1.jsonl | 112 |
| train_response_rag_covered_chat_v1.jsonl | 453 |
| train_response_rag_uncovered_v1.jsonl | 107 |
| rag_context_misses_v1.jsonl | 135 |

Problem records: 0. Retrieval paths: intent_pool 659, whole_kb_fallback 13.

## Checks

| check | result |
|---|---|
| intent pools file unchanged since the build (sha256) | PASS |
| intent pools were built from the train split only | PASS |
| all 672 records: roles, non-empty context, KB-only chunks, rebuilt prompt, unchanged gold reply, retrieval re-run from message + extractor output only, coverage flags | PASS |
| train/val membership equals the Step 2 split | PASS |
| train and val disjoint; together all 672 source records once | PASS |
| covered + uncovered partition the train file exactly | PASS |
| misses file lists exactly the records missing a cited or gold chunk | PASS |
| language distribution identical to the Step 2 files | PASS |
| extractor output covers all train ids and was produced from train messages only | PASS |
| locked test files match recorded SHA-256 | PASS |
| no test id appears in any file | PASS |
| no test customer message appears in any prompt | PASS |
| no test response prompt (message + context) appears in train/val files | PASS |

## Result

ALL CHECKS PASSED
