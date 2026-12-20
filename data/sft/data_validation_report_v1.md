# Chat-data validation report v1

Format `chat_v1`, prompts `prompt_v1`. Source: `data/full/train_*_v1.jsonl` (672 records). Test files were not converted and were only read for separation checks.

## Record counts

| file | records |
|---|---|
| train_extraction_chat_v1.jsonl | 560 |
| train_response_chat_v1.jsonl | 560 |
| val_extraction_chat_v1.jsonl | 112 |
| val_response_chat_v1.jsonl | 112 |

Rejected / problematic records: 0. The converter drops nothing: train + val = all 672 source records.

## Checks

| check | result |
|---|---|
| locked test files match recorded SHA-256 | PASS |
| train_extraction: all 560 records valid (roles, prompts, assistant output, KB context) | PASS |
| train_response: all 560 records valid (roles, prompts, assistant output, KB context) | PASS |
| val_extraction: all 112 records valid (roles, prompts, assistant output, KB context) | PASS |
| val_response: all 112 records valid (roles, prompts, assistant output, KB context) | PASS |
| train+val language counts equal the source train counts | PASS |
| extraction: train and val have the same ids as each other's task counterpart | PASS |
| response: train and val have the same ids as each other's task counterpart | PASS |
| train and val are disjoint | PASS |
| train + val cover every source train record exactly once | PASS |
| no test id in any training/validation file | PASS |
| no exact message overlap train/val/test | PASS |
| no test response-prompt (message + context) appears in train/val | PASS |
| validation (scenario, language, phrasing) groups never occur in train | PASS |
| every scenario still has train data in all 3 languages | PASS |
| every scenario has exactly one held-out group in val | PASS |
| no train/val near-duplicate messages (>= 0.85) | PASS |
| no train+val / test near-duplicate messages (>= 0.85) | PASS |
| no order id shared between train/val and test (informational) | PASS |
| chat template: prompt is an exact prefix of the full text and the assistant turn ends with <|im_end|> | PASS |

## Language distribution

| file | bn | en | banglish |
|---|---|---|---|
| train_extraction | 186 | 186 | 188 |
| train_response | 186 | 186 | 188 |
| val_extraction | 38 | 38 | 36 |
| val_response | 38 | 38 | 36 |

Source train: bn 224, en 224, banglish 224.

## Intent distribution

| file | delivery_delay | general_support | order_cancellation | order_status | payment_failure | product_inquiry | refund_request | return_exchange |
|---|---|---|---|---|---|---|---|---|
| train_extraction | 70 | 70 | 70 | 70 | 70 | 70 | 70 | 70 |
| train_response | 70 | 70 | 70 | 70 | 70 | 70 | 70 | 70 |
| val_extraction | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 |
| val_response | 14 | 14 | 14 | 14 | 14 | 14 | 14 | 14 |

## Reply type (response files) distribution

| file | abstain | answer | answer_with_handoff | clarify |
|---|---|---|---|---|
| train_response | 20 | 405 | 115 | 20 |
| val_response | 4 | 80 | 24 | 4 |

## Separation

- train ids 560, val ids 112, test ids 168 (test not converted).
- train/val near-duplicate pairs (>= 0.85): 0; train+val / test: 0.
- test gold replies that also occur word-for-word as a train/val reply: 138 of 168 (82%). Replies are assembled from shared KB-tied sentences, so the same reply text recurs across scenarios. The inputs differ (no prompt overlap); but a high test score for Task 2 can partly be memorised reply text.
- validation groups: 56 (one per scenario); groups shared with train: 0.

## Token lengths

tokenizer `Qwen/Qwen2.5-1.5B-Instruct` (used only to measure; not a model decision)

| split | task | n | median | p95 | max |
|---|---|---|---|---|---|
| train | extraction | 560 | 610 | 684 | 748 |
| train | response | 560 | 556 | 909 | 1443 |
| val | extraction | 112 | 610 | 689 | 719 |
| val | response | 112 | 552 | 961 | 1068 |

## Result

ALL CHECKS PASSED
