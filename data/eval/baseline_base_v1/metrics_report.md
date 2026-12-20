# Evaluation report: baseline_base_v1

Model: `Qwen/Qwen2.5-1.5B-Instruct` (no adapter, base model)
Prompts: prompt_v1 (zero-shot). Metrics: metrics_v1. Decoding: greedy, max_new_tokens extraction 200, response 256.
Test files (locked, unchanged): test_extraction_v1.jsonl `2fae95aa6829`, test_response_v1.jsonl `543d93c67a11`

## Task 1: extraction

n = 168

| metric | value |
|---|---|
| JSON valid | 1.0 |
| schema valid | 0.3452 |
| language accuracy | 0.5238 |
| intent accuracy | 0.6786 (95% CI [0.6071, 0.744]) |
| intent macro-F1 | 0.6744 |
| all entities exact | 0.5893 |
| **full exact match** (language + intent + 4 entities) | **0.2619** (95% CI [0.2024, 0.3333]) |
| entity micro-F1 (non-null values) | 0.6522 |
| search_query token-F1 | 0.2089 |
| search_query leaks an ID/number | 0.0417 |

Per-entity accuracy (null counts as correct when gold is null): order_id 0.8274, product 0.8393, payment_method 0.8929, amount_bdt 0.9643

| entity | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| order_id | 31 | 22 | 15 | 0.5849 | 0.6739 | 0.6263 |
| product | 25 | 22 | 11 | 0.5319 | 0.6944 | 0.6024 |
| payment_method | 30 | 16 | 4 | 0.6522 | 0.8824 | 0.75 |
| amount_bdt | 4 | 5 | 1 | 0.4444 | 0.8 | 0.5714 |

**by_language**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| banglish | 56 | 1.0 | 0.625 | 0.5 | 0.3214 |
| bn | 56 | 1.0 | 0.5357 | 0.5179 | 0.0 |
| en | 56 | 1.0 | 0.875 | 0.75 | 0.4643 |

**by_intent**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| delivery_delay | 21 | 1.0 | 0.6667 | 0.7619 | 0.4762 |
| general_support | 21 | 1.0 | 0.4762 | 0.7619 | 0.2857 |
| order_cancellation | 21 | 1.0 | 0.7143 | 0.619 | 0.381 |
| order_status | 21 | 1.0 | 1.0 | 0.6667 | 0.2857 |
| payment_failure | 21 | 1.0 | 0.7143 | 0.4762 | 0.1905 |
| product_inquiry | 21 | 1.0 | 1.0 | 0.6667 | 0.2381 |
| refund_request | 21 | 1.0 | 0.4286 | 0.381 | 0.1429 |
| return_exchange | 21 | 1.0 | 0.4286 | 0.381 | 0.0952 |

**by_difficulty**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| easy | 42 | 1.0 | 0.8095 | 0.5238 | 0.3095 |
| hard | 45 | 1.0 | 0.6222 | 0.6444 | 0.2889 |
| medium | 81 | 1.0 | 0.642 | 0.5926 | 0.2222 |

**by_case_type**

| group | n | json valid | intent | entities | exact |
|---|---|---|---|---|---|
| ambiguous | 21 | 1.0 | 0.619 | 0.8571 | 0.381 |
| missing_info | 12 | 1.0 | 0.75 | 0.4167 | 0.1667 |
| multi_intent | 6 | 1.0 | 0.5 | 0.3333 | 0.1667 |
| noisy | 12 | 1.0 | 0.5833 | 0.4167 | 0.25 |
| out_of_scope | 6 | 1.0 | 0.8333 | 0.8333 | 0.3333 |
| standard | 111 | 1.0 | 0.6937 | 0.5766 | 0.2523 |

Top intent confusions: return_exchange->product_inquiry x8; refund_request->return_exchange x7; order_cancellation->refund_request x4; delivery_delay->order_status x3; general_support->INVALID x3; general_support->order_status x3; general_support->product_inquiry x3; delivery_delay->refund_request x2

## Task 2: reply generation (oracle retrieval: context = gold chunks + distractor)

n = 168

| metric | value |
|---|---|
| **strict pass** (rule-clean and right behaviour for its reply type) | **0.2917** (95% CI [0.2202, 0.3631]) |
| rule-clean (no violation of KB-grounding rules) | 0.494 (95% CI [0.4167, 0.5655]) |
| behaviour correct for gold reply type | 0.5357 |
| exact match vs gold reply | 0.0 |
| token-F1 vs gold reply | 0.1511 |
| ROUGE-L vs gold reply | 0.1211 |
| key-number recall (n=98) | 0.3286 |
| distractor-number leak rate (n=48) | 0.0 |
| support mentioned, gold = handoff | 0.1765 |
| support mentioned, gold = not handoff (informational) | 0.1269 |
| length ratio vs gold | 1.37 |

Rule violation rate (share of replies with at least one hit): clarify 0.0298, empty 0.0, guarantee 0.0298, invented_number 0.0238, invented_procedure 0.0, language 0.3333, multi_issue 0.0238, reply_id 0.0, unsupported_number 0.0952, unsupported_range 0.0, working_days 0.0298

| gold reply type | n | behaviour ok | rule-clean | strict pass |
|---|---|---|---|---|
| abstain | 6 | 0.6667 | 0.5 | 0.3333 |
| answer | 122 | 0.6475 | 0.5164 | 0.3525 |
| answer_with_handoff | 34 | 0.1765 | 0.5 | 0.1176 |
| clarify | 6 | 0.1667 | 0.0 | 0.0 |

**by_language**

| group | n | clean | behaviour | strict | token-F1 |
|---|---|---|---|---|---|
| banglish | 56 | 0.0 | 0.4643 | 0.0 | 0.005 |
| bn | 56 | 0.7679 | 0.4286 | 0.3214 | 0.1055 |
| en | 56 | 0.7143 | 0.7143 | 0.5536 | 0.3428 |

**by_intent**

| group | n | clean | behaviour | strict | token-F1 |
|---|---|---|---|---|---|
| delivery_delay | 21 | 0.5238 | 0.3333 | 0.2857 | 0.1583 |
| general_support | 21 | 0.5714 | 0.8095 | 0.4762 | 0.1474 |
| order_cancellation | 21 | 0.4762 | 0.619 | 0.2857 | 0.1791 |
| order_status | 21 | 0.619 | 0.619 | 0.381 | 0.1759 |
| payment_failure | 21 | 0.381 | 0.381 | 0.1429 | 0.1398 |
| product_inquiry | 21 | 0.5714 | 0.8571 | 0.4762 | 0.1158 |
| refund_request | 21 | 0.381 | 0.4762 | 0.1905 | 0.167 |
| return_exchange | 21 | 0.4286 | 0.1905 | 0.0952 | 0.1256 |

**by_difficulty**

| group | n | clean | behaviour | strict | token-F1 |
|---|---|---|---|---|---|
| easy | 42 | 0.5 | 0.7619 | 0.4286 | 0.1611 |
| hard | 45 | 0.4889 | 0.4 | 0.1778 | 0.1477 |
| medium | 81 | 0.4938 | 0.4938 | 0.284 | 0.1478 |

See `docs/evaluation_methodology.md` for definitions and limitations.
