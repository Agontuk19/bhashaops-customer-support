# Chat format and split strategy (chat_v1, prompts prompt_v1)

Step 2 of BhashaOps: the generated train data converted to model-ready chat files. Nothing here chooses the final base model.

## Files (`data/sft/`)

| file | records | content |
|---|---|---|
| `train_extraction_chat_v1.jsonl` | 560 | Task 1 training |
| `val_extraction_chat_v1.jsonl` | 112 | Task 1 validation (model selection, tuning) |
| `train_response_chat_v1.jsonl` | 560 | Task 2 training |
| `val_response_chat_v1.jsonl` | 112 | Task 2 validation |
| `split_manifest_v1.json` | 672 ids | per source id: split, scenario, language, phrasing |
| `data_validation_report_v1.md` | | all checks and counts |

Scripts: `scripts/convert_to_chat.py` (conversion), `scripts/validate_chat_data.py` (independent validation). Rerun: `python3 scripts/convert_to_chat.py && .venv/bin/python scripts/validate_chat_data.py --tokenizer Qwen/Qwen2.5-1.5B-Instruct`.

## Record format

One JSON object per line:

```json
{"id": "train-ext-0001",
 "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
 "meta": {"source_id", "source_file", "split", "task", "language", "intent", "difficulty", "case_type", "needs_support",
          "prompt_version", "format_version", "review_status": "unreviewed",
          "reply_type", "gold_kb_ids", "cites_kb_ids", "distractor_kb_ids", "source_extraction_id"}}
```

The last five meta fields exist only in response files. `id` is the original dataset id (`train-ext-NNNN`, `train-rsp-NNNN`), also for validation records, so every prediction traces back to `data/full/train_*_v1.jsonl`. `meta` is for tracing and slicing; training should use `messages` only.

**Roles.** Exactly `system`, `user`, `assistant`, in that order, one each. This is the standard conversational format that Qwen2.5 instruct models use (ChatML: `<|im_start|>role ... <|im_end|>`); applying the Qwen2.5-1.5B-Instruct template to every record was checked (the prompt is an exact prefix of the full text and the assistant turn ends with `<|im_end|>`). The same format is used by the other Qwen2.5 instruct sizes, but nothing was verified for them, and the model choice stays open.

**Task 1, extraction.**
- system = `EXTRACT_SYSTEM`, user = `Customer message:\n<message>`.
- assistant = the gold label as single-line JSON, keys in the prompt's order: `{"language": ..., "intent": ..., "entities": {"order_id", "product", "payment_method", "amount_bdt"}, "search_query": ...}`.
- Normalisations (for example `bb 10482931` becomes `BB10482931`, Bangla digits become integers) are in the label, so the model learns them.

**Task 2, response.**
- system = `RESPONSE_SYSTEM`; user = customer message, extracted fields (language, intent, entities as JSON) and the KB context (`[KB-xx] title\ntext` per chunk: gold chunks plus a distractor in about a third of records, in their stored order).
- assistant = the gold reply, unchanged.
- The extracted fields are the gold ones (oracle), the same as in the evaluation.

**Single source of truth.** Both prompts are imported from `scripts/eval_lib.py`, the code that produced the Step 1 baseline, so training and evaluation prompts are identical. The validator rebuilds every system and user message from the source records and requires an exact match. If a prompt changes, bump `PROMPT_VERSION` and regenerate both the data and the baseline.

**No new information.** Assistant text is copied byte for byte from the source label or reply (checked), KB chunk text is checked against `kb_v1.json`, and each reply is re-run through the dataset rule validator. Nothing was paraphrased or added.

**Loss masking.** Step 3 should compute loss on the assistant turn only. The prompt part is the same text with `add_generation_prompt=True`, so the split point is exact. Each record is about 550–1,450 tokens (Qwen2.5 tokenizer: median about 610 for extraction and 556 for response; p95 up to 961; max 1,443), most of it the fixed system prompt. That is wasteful on a T4, and shortening the system prompt would be a Step 3 option, but it needs a baseline re-run to stay comparable.

## Split strategy

- **Test (168) is locked.** The test files were not converted and are not read by the converter. Their SHA-256 is verified at the start of validation and still matches `data/full/test_checksums.sha256`.
- **Validation is cut from the 672 train records**, 112 records (16.7%), identical for both tasks (the response record of an extraction id is always in the same split).
- **Group split, not random.** Train records come from 56 scenarios x 3 languages x 2 phrasings x 2 samples. A random split would put near-identical sentences on both sides and make validation look better than it should. So whole (scenario, language, phrasing) groups are held out: exactly one group per scenario (language rotates bn/en/banglish, phrasing alternates 0/1). Validation therefore measures a new phrasing of a seen scenario, the same kind of generalisation the test set measures. Every scenario keeps train data in all three languages.
- **Recovering the groups.** Records do not store their scenario, so `convert_to_chat.py` replays the deterministic generator (same seed) and matches each message. All 672 were matched, and the recovered language and intent equal the labels.
- **Distributions.** Language: train bn 186 / en 186 / banglish 188, val 38 / 38 / 36 (source 224 each; the 1:1:1 balance is approximate, not exact, after the split). Intent: 70 per intent in train, 14 in val. Reply types: train 405 answer / 115 handoff / 20 clarify / 20 abstain, val 80 / 24 / 4 / 4.

## Leakage verification (all in the validation report)

No shared ids, exact messages or near-duplicate messages (similarity >= 0.85) between train, validation and test; no test response prompt appears in train/val; no validation group appears in train; train + val cover the 672 source records exactly once; no order ID overlaps with test.

## Known limitations

1. **Reply text repeats across splits.** 138 of 168 test gold replies (82%) also occur word for word as a train/val reply, and 86 of 112 validation replies occur in train, because replies are assembled from a small set of KB-tied sentences. The prompts differ, so this is not input leakage, but a high Task 2 score can partly mean "learned the template reply". Pay more attention to the rule-based metrics, to rare reply types and to the per-scenario errors than to token-F1.
2. **Validation shares pools with train.** Validation phrasings differ from train, but openers, closers, city and product lists come from the same pool as train (only test has its own pool third), so validation is somewhat easier than test. Use test only for the final report, and validation for choices.
3. **Small validation set.** 112 records (4 clarify, 4 abstain), so its differences are noisy. After model selection, a final fit on train + val is possible; that choice belongs to Step 3.
4. **Unreviewed data.** All records are `review_status: unreviewed`; Bangla and Banglish naturalness has not been checked by a person.
5. **Oracle fields.** Response training uses gold extracted fields and gold retrieved chunks. At inference these will come from the extractor and from retrieval, so errors will compound.
