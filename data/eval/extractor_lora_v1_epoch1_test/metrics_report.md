# Evaluation report: extractor_lora_v1_epoch1_test

Model: `Qwen/Qwen2.5-1.5B-Instruct` + adapter `data/adapters/extractor_lora_v1/adapter_epoch1`
Prompts: prompt_v1 (zero-shot). Metrics: metrics_v1. Decoding: greedy, max_new_tokens extraction 200, response 256.
Test files (locked, unchanged): test_extraction_v1.jsonl `2fae95aa6829`, test_response_v1.jsonl `543d93c67a11`

## Task 1: extraction

n = 168

| metric | value |
|---|---|
| JSON valid | 1.0 |
| schema valid | 0.994 |
| language accuracy | 0.994 |
| intent accuracy | 0.8869 (95% CI [0.8393, 0.9345]) |
| intent macro-F1 | 0.8902 |
| all entities exact | 0.9405 |
| **full exact match** (language + intent + 4 entities) | **0.8571** (95% CI [0.8036, 0.9107]) |
| entity micro-F1 (non-null values) | 0.9536 |
| search_query token-F1 | 0.6115 |
| search_query leaks an ID/number | 0.0 |

Per-entity accuracy (null counts as correct when gold is null): order_id 1.0, product 0.9643, payment_method 0.9762, amount_bdt 1.0

| entity | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| order_id | 46 | 0 | 0 | 1.0 | 1.0 | 1.0 |
| product | 31 | 2 | 5 | 0.9394 | 0.8611 | 0.8986 |
| payment_method | 31 | 1 | 3 | 0.9688 | 0.9118 | 0.9394 |
| amount_bdt | 5 | 0 | 0 | 1.0 | 1.0 | 1.0 |

**by_language**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| banglish | 56 | 1.0 | 0.8214 | 0.8929 | 0.7679 |
| bn | 56 | 1.0 | 0.9286 | 0.9286 | 0.8929 |
| en | 56 | 1.0 | 0.9107 | 1.0 | 0.9107 |

**by_intent**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| delivery_delay | 21 | 1.0 | 0.9048 | 1.0 | 0.9048 |
| general_support | 21 | 1.0 | 0.8571 | 1.0 | 0.8571 |
| order_cancellation | 21 | 1.0 | 0.8571 | 1.0 | 0.8571 |
| order_status | 21 | 1.0 | 0.8571 | 1.0 | 0.8571 |
| payment_failure | 21 | 1.0 | 0.8095 | 0.8571 | 0.7619 |
| product_inquiry | 21 | 1.0 | 1.0 | 0.9048 | 0.9048 |
| refund_request | 21 | 1.0 | 0.9048 | 0.9048 | 0.9048 |
| return_exchange | 21 | 1.0 | 0.9048 | 0.8571 | 0.8095 |

**by_difficulty**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| easy | 42 | 1.0 | 0.881 | 0.9762 | 0.8571 |
| hard | 45 | 1.0 | 0.9111 | 0.9556 | 0.8889 |
| medium | 81 | 1.0 | 0.8765 | 0.9136 | 0.8395 |

**by_case_type**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| ambiguous | 21 | 1.0 | 0.9048 | 1.0 | 0.9048 |
| missing_info | 12 | 1.0 | 0.8333 | 0.9167 | 0.8333 |
| multi_intent | 6 | 1.0 | 1.0 | 1.0 | 1.0 |
| noisy | 12 | 1.0 | 0.8333 | 0.8333 | 0.75 |
| out_of_scope | 6 | 1.0 | 1.0 | 1.0 | 1.0 |
| standard | 111 | 1.0 | 0.8829 | 0.9369 | 0.8468 |

Top intent confusions: order_status->delivery_delay x3; order_cancellation->refund_request x3; delivery_delay->order_status x2; payment_failure->order_status x2; general_support->order_cancellation x2; refund_request->order_cancellation x1; refund_request->product_inquiry x1; return_exchange->product_inquiry x1

See `docs/evaluation_methodology.md` for definitions and limitations.
