> **Update (after Step 5/6):** this document describes the FIRST build of the reply data, made from the UNTRAINED extractor (coverage 0.799, 453 covered / 107 uncovered train records). That build is preserved in `data/sft/step4_baseline_extractor_v1/`. The files `data/sft/*_response_rag_*_v1.*` were later rebuilt from out-of-fold predictions of the trained extractor (run `extractor_oof_v1`): coverage 0.931, 530 covered / 30 uncovered, validation 0.861. See `docs/extractor_training.md` and `docs/reply_training.md`. Numbers below are the original build.

# Reply-training data with retrieved contexts (Step 4, context version rag_ctx_v1)

Goal: train the reply model on the context it will actually see at inference (chunks chosen by the retrieval pipeline from the extractor's output), not on hand-picked ideal chunks.

## Pipeline

```
customer message --> extractor (Task 1) --> predicted intent + predicted search_query
                                                  |
        predicted intent valid? --yes--> intent pool of that intent (about 8 chunks)
                                |
                                +--no / retrieval fails--> whole KB (all 44 chunks)
        chunks ordered by embedding similarity to  "message + predicted search_query"
        + KB-41 rule (a chunk quoting "working days" pulls in KB-41)
                                                  |
                      reply prompt (same prompt_v1 text as before) --> assistant = unchanged gold reply
```

- **Extractor output:** the only extractor that exists is the untrained base model (Qwen2.5-1.5B-Instruct, prompt_v1, greedy), so `scripts/run_extractor_on_train.py` ran it on the 672 train messages (about 18 minutes; test messages were not touched). Output: `data/sft/extractor_outputs/extractor_baseline_train_v1/`.
- **Retrieval:** `scripts/rag_pipeline.py` (MiniLM embeddings, FAISS), unchanged. Gold intent, gold search query and gold chunk ids are never passed to it. They are used only afterwards to measure coverage.
- **Builder:** `scripts/build_rag_reply_data.py --extractor-run <run>` writes the new files. Re-running it with another extractor run (for example a fine-tuned one) rebuilds everything in one command.
- **Validator:** `scripts/validate_rag_chat_data.py` rebuilds prompts from source data, re-runs retrieval from message + extractor output only, and compares. 13 of 13 checks pass; it was also tested on a deliberately corrupted copy and caught each injected fault.

## Files (`data/sft/`, all new; Step 2 files are untouched)

| file | records | content |
|---|---|---|
| `train_response_rag_chat_v1.jsonl` | 560 | every train record, retrieved context, coverage flags in `meta` |
| `val_response_rag_chat_v1.jsonl` | 112 | every validation record (same split as Step 2) |
| `train_response_rag_covered_chat_v1.jsonl` | 453 | train records whose context contains every chunk the gold reply cites |
| `train_response_rag_uncovered_v1.jsonl` | 107 | the other train records: kept, not dropped |
| `rag_context_misses_v1.jsonl` | 135 | every record missing a cited or gold chunk (train and validation) |
| `rag_context_manifest_v1.json` | | config, pool hash, counts |
| `rag_coverage_report_v1.md`, `rag_data_validation_report_v1.md` | | the two reports |

New `meta` fields: `retrieval_path`, `retrieved_kb_ids`, `extra_context_ids`, `predicted_intent`, `predicted_intent_valid`, `intent_correct`, `predicted_search_query`, `covers_gold`, `covers_cites`, `missing_cites`, `missing_gold`, `context_tokens`, `prompt_tokens`, `context_version`, `extractor_run`. `distractor_kb_ids` no longer exists: extra chunks now come from retrieval.

## Results (details in `rag_coverage_report_v1.md`)

- 672 records processed (560 train, 112 validation), 0 test records.
- **Intent-pool retrieval 98.1% (659), whole-KB fallback 1.9% (13).** The extractor's intent was right for 70.5% of records and valid for 98.1%.
- **Context size:** 299 tokens on average (8.3 chunks): 273 for the pool path, 1,609 for fallback. Full prompts: median 761, p95 1,149, max 2,243 tokens.
- **Coverage of the chunks the reply needs** (gold = all chunks retrieval should return, cited = what the reply relies on):

| group | all gold present | all cited present |
|---|---|---|
| all 672 | 0.799 | 0.799 |
| validation (112, the honest estimate) | 0.777 | 0.787 |
| Bangla / Banglish / English | 0.652 / 0.821 / 0.924 | 0.653 / 0.824 / 0.921 |
| extractor intent correct (474) | 1.000 | 1.000 |
| extractor intent wrong or invalid (198) | 0.318 | 0.326 |

- **Every miss (130 records, 19.3%) is caused by a wrong or invalid intent.** When the intent is right, coverage is 100%. The weakest intents: return_exchange 0.56, general_support 0.66, refund_request 0.69. Chunks most often missing: KB-20, KB-22 (return window and how to request a return), KB-41, KB-18, KB-21, KB-17.
- The train-split rows are optimistic (the pools were built from them); use the validation row.

## Design issues, and what was done about them

1. **The extractor is untrained, so contexts are only as good as its intent guess (70.5%).** The rebuild is faithful to the pipeline "as it would run today", but today's extractor is not the one that will exist after Task 1 training. A fine-tuned extractor should raise coverage a lot, since coverage equals intent accuracy here. Not measured yet.
2. **Uncovered records teach ungrounded answers.** For 107 train records (19%) the gold reply states facts whose chunk is not in the prompt (for example a return-window reply with no return-policy chunk). Training on them rewards inventing facts, against the "use only the context" rule. They are therefore flagged and split into their own file instead of being silently mixed in or deleted.
3. **Covered-only training is easier and skewed.** The 453 covered records contain only cases the extractor got right, and are unbalanced: Bangla 122 (of 186), Banglish 158, English 173; return_exchange 39 and general_support 46 (of 70 each), refund_request 52. Using only these under-trains exactly the hard, low-coverage groups. Validation keeps all 112 records, so it reflects real conditions.
4. **The "extracted fields" block still holds gold values.** The prompt shows language, intent and entities. Filling them with the baseline extractor's guesses would put contradictions in the prompt (for example a wrong language or invented order ID in the block, while the gold reply uses the true one). So that block keeps the gold values from Step 2; only the context is retrieved. This is the main remaining difference from inference; with a good fine-tuned extractor the gap should be small.
5. **Intent pools are circular on training data.** They are built from the train split's gold chunks, so train rows are covered by construction; only validation and test are fair. No test data was used for any retrieval choice, and the pool file hash is recorded.
6. **Context is now longer and noisier.** About 8 chunks (about 2.6 needed) instead of 3-4: more distractors to ignore, and fallback prompts up to 2,243 tokens. Check this against the T4's memory in the training step.
7. **Evaluation consistency.** The Step 1 baseline for Task 2 used oracle contexts. A model trained on these data must be compared with a baseline run through the same retrieval, otherwise the numbers are not comparable. That baseline run and the matching evaluation option are not built yet; they need to be added before training results are read. The locked test set was not touched.

## Options for training (your decision)

A. **Train on the covered subset (453)**: grounded targets, but easier and skewed.
B. **Train on all 560**: balanced, but 19% ungrounded targets.
C. **Train the extractor first, then rebuild this data** with out-of-fold predictions from the fine-tuned extractor (`--extractor-run`), which is the closest match to inference and removes most misses. This needs LoRA training of Task 1, which was out of scope for this step.
