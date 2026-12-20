# Evaluation methodology (prompt_v1 / metrics_v1)

Step 1 of the BhashaOps pipeline: a reusable evaluation for both tasks and the **base-model baseline**. The same script is used later for the LoRA-tuned model, with the same prompts, so numbers are comparable.

## Files

| file | role |
|---|---|
| `scripts/eval_lib.py` | prompts, output parsing, metrics (no torch needed) |
| `scripts/run_eval.py` | generation (transformers, greedy), scoring, artifacts, lock checks |
| `scripts/test_eval.py` | scorer self-tests: gold outputs score 1.0, bad outputs are caught (26 checks) |
| `data/full/test_checksums.sha256` | SHA-256 of the two locked test files |
| `data/eval/<run>/` | `config.json`, `predictions_*.jsonl`, `scores_*.jsonl`, `metrics.json`, `metrics_report.md` |
| `requirements.txt` | pinned library versions (earlier runs used the same pins without peft, accelerate, gradio, fastapi, uvicorn) |

Reproduce: `python3 -m venv .venv && .venv/bin/pip install -r requirements-eval.txt && .venv/bin/python scripts/run_eval.py --run-name baseline_base_v1`. Re-score saved predictions without a model: add `--score-only`.

## Leakage and lock protection

- Test files are `chmod 444` and their checksums are recorded. `run_eval.py` verifies them before generation and again after scoring, and aborts on any mismatch. The script only opens them for reading.
- It asserts that no test message also appears in the train file, and that the gold reply is not inside any response prompt. The extraction prompt contains only the system prompt and the customer message, never a label.
- The prompts were written once, zero-shot, from the spec. They were not tuned on the test set (the smoke test used 8 test records only to check that the pipeline runs; its output was deleted and no prompt was changed afterwards).
- Limits: the lock protects against accidental edits, not against a person who edits the file and the checksum together. Later steps must not train on, or choose hyper-parameters from, this test set; use a validation slice cut from train for that.

## Task 1: extraction (input: message only)

Output must be one JSON object. The first parseable JSON object in the output is used (code fences and surrounding prose are tolerated and not penalised; they are reported through the validity metrics only if no JSON parses).

| metric | definition |
|---|---|
| JSON valid | an object parses |
| schema valid | exact key set, enums, types (amount must be an int) |
| language / intent accuracy | exact string match; intent and language macro-F1 also reported |
| entity accuracy | per field; `null == null` counts as correct |
| entity precision/recall/F1 | over non-null values: TP = right value, FP = predicted value that is wrong or invented, FN = gold value missed or wrong |
| entities exact | all four entities right |
| **full exact match (headline)** | language + intent + all four entities right |
| search_query token-F1 | word overlap with the gold query; informational only because many good queries are phrased differently |
| search_query leaks entity | query contains an ID or a number |

Normalisation: strings are lower-cased and trimmed, order IDs upper-cased. Nothing else is repaired (no "BB-1234" to "BB1234" fixing), so format errors count. An invalid or missing JSON scores wrong on every field. Breakdowns by language, intent, difficulty and case type, a top-confusions list, and bootstrap 95% confidence intervals (1,000 resamples) for the headline rates are in `metrics.json`.

## Task 2: reply generation (input: message, extracted fields, KB context)

Open-ended text has no single correct answer, so the headline is rule-based and uses the same checks as the dataset validator, applied to the model's reply with the gold record's metadata:

- **Rule-clean**: none of: reply in the wrong language/script; a number or timeline not present in the cited chunks or the message; a range without "working days" wording; a guaranteed outcome; an invented procedure (restart, reinstall, cache...); a phone/ID-like long number; a wrong order ID; empty output; a clarify-type case without a question; a multi-issue/app-crash case that ignores the second issue.
- **Behaviour correct for the gold reply type**: clarify -> asks a question; handoff -> mentions the support team; abstain -> says it lacks the information (keyword check in en/bn/Banglish); answer -> at least half of the numbers in the gold reply are present (or the gold reply has none).
- **Strict pass (headline)** = rule-clean and behaviour correct.
- Informational: key-number recall, distractor-number leak (a number that exists only in the distractor chunk), support-mention rate for non-handoff cases, token-F1 and ROUGE-L against the gold reply, exact match against the gold reply, and the length ratio.

## Baseline definition

`baseline_base_v1`: `Qwen/Qwen2.5-1.5B-Instruct`, no adapter, zero-shot with the prompts in `eval_lib.py`, greedy decoding, `max_new_tokens` 200 (extraction) and 256 (response), fp16 on Apple MPS, batch size 8, transformers/torch versions in `config.json`. The exact weights revision is recorded in `config.json` (`runtime.model_commit`).

## Known limitations

1. **Template-based test set.** Test messages are new phrasings of the same 56 scenarios as train. Scores measure generalisation to new wording, not to new situations or real customers. A fine-tuned model will likely look very strong here; do not read that as production readiness.
2. **Gold replies come from templates.** Token-F1/ROUGE-L reward copying the template wording and punish valid alternatives; exact match against the gold reply is only meaningful after fine-tuning. The rule-based metrics are the better signal.
3. **Rule checks are heuristic.** They catch invented numbers, guarantees, listed bad procedures and wrong language, but cannot detect a fluent, wrong claim that uses no number or listed keyword, nor judge naturalness or politeness of Bangla/Banglish. The abstain, handoff and clarify behaviour tests are keyword-based and can be fooled.
4. **No human evaluation.** Dataset and predictions are unreviewed. No LLM judge is used.
5. **Oracle retrieval.** Task 2 receives the gold chunks plus a distractor in about a third of cases, so it measures generation given good retrieval, not the full RAG pipeline. Retrieval is measured separately in a later step.
6. **Small test set.** 168 records; the confidence intervals are wide (several points), and per-group cells have 7 to 63 records. Do not over-read small differences.
7. **Decoding and hardware.** Greedy decoding is deterministic for a given setup, but fp16 and batched left-padding can change a few outputs across devices or batch sizes (for example Kaggle T4 vs. Apple MPS). Compare runs on the same setup when possible.
8. **Search-query quality** is only approximated by word overlap.
9. **Zero-shot prompt.** The baseline uses one prompt. A few-shot prompt would likely score higher; the baseline shows what the untuned model does with the task instructions, which is the fair reference for a model fine-tuned on the same instructions.
