# Pilot quality report v2

Corrected 72-example pilot. The v1 files are untouched. Spec: `docs/generation_spec_v2.md`. All records are `review_status: unreviewed`.

## Validation

- Records: 72 extraction, 72 response. JSONL parses, schema checked.
- Errors: 0. Warnings: 0.
- Cited KB ids exist, context text equals KB text, cites subset of gold: checked, 0 errors.
- Language/script consistency, entity grounding, numeric/range support from cited chunks, guarantee wording, invented-procedure wording, metadata invariants: checked.

- Near-duplicate messages (>= 0.85): 0

**Honest limit:** the automatic checks passed v1 with 0 errors too, so they cannot find the semantic flaws a reviewer found. The v2 correctness rests on a manual audit of all 72 records (below) plus these checks. Naturalness of Bangla/Banglish is not machine-checkable.

## Changes v1 -> v2 (24 records changed)

| record | changed fields | why |
|---|---|---|
| pilot-rsp-0006 | needs_support, reply_type | Contact-support sentence is conditional ('if it is past that time'), so no immediate handoff. |
| pilot-rsp-0010 | needs_support, reply_type | 8 calendar days, location unknown: not provably past 3-5 working days. Reply is already conditional. |
| pilot-rsp-0013 | needs_support, reply_type | 8 calendar days, location unknown: not provably past the window. Reply is already conditional. |
| pilot-rsp-0014 | needs_support, reply, reply_type | 6 calendar days outside Dhaka can still be within 3-5 working days. Reply no longer implies the order is late. |
| pilot-rsp-0015 | needs_support, reply_type | 3 calendar days in Dhaka is not provably late. Reply is already conditional. |
| pilot-rsp-0016 | needs_support, reply_type | 7 calendar days, location unknown: not provably past the window. Reply is already conditional. |
| pilot-rsp-0020 | cites, gold, needs_support, reply, reply_type | Refund time counts from when BazarBox receives the returned item, not from sending. Receipt is unconfirmed, so the support instruction is conditional. |
| pilot-rsp-0026 | needs_support, reply, reply_type | '12 days since return' is calendar days since sending. Refund time counts working days from receipt, so the support instruction is conditional. |
| pilot-rsp-0027 | cites, reply, reply_type | Customer only says they want money back. Replaced the list of refund scenarios with one focused question. |
| pilot-rsp-0030 |  | No wording change. Flagged a KB gap: nothing says what to do for a wrong item reported after the 7-day window. |
| pilot-rsp-0035 | reply | Reply assumed all exchange conditions were met. The customer said they tried the item on, so 'unused' is unconfirmed. |
| pilot-rsp-0036 | cites, reply | Reply implied a refund. Now: submit Return/Exchange within 7 days, support verifies the claim, no outcome promised. |
| pilot-rsp-0038 | needs_support, reply, reply_type | 8 calendar days is not provably past 3-5 working days. Support instruction made conditional. |
| pilot-rsp-0042 | cites, gold, reply | Message had two issues (money deducted, app crashing). Reply ignored the app problem and treated a calendar week as passed working days. |
| pilot-rsp-0045 | needs_support, reply_type | 6 calendar days is not provably past 3-5 working days. Reply is already conditional. |
| pilot-rsp-0048 | cites, gold, reply | Message had a secondary complaint (5 days, not arrived). Added the delivery-time policy so it is not silently ignored. |
| pilot-rsp-0055 | reply_type | Directing to the product page for a dynamic price is a supported answer (KB-36), not an abstain. |
| pilot-rsp-0057 | reply_type | Directing to the product page for live stock is a supported answer (KB-35), not an abstain. |
| pilot-rsp-0058 | cites, gold, reply | Reply assumed this specific product counts as electronics and is covered. Now hedged and points to product details. |
| pilot-rsp-0060 | reply_type | Directing to the product page for live stock is a supported answer (KB-35), not an abstain. |
| pilot-rsp-0062 | cites, gold, reply | Reply assumed this specific product is covered. Now hedged and points to product details. |
| pilot-rsp-0063 | reply, reply_type | Reply did not claim colour availability is on the product page (KB does not say so). Dynamic stock/price pointers are a supported answer, not an abstain. |
| pilot-rsp-0066 | reply | Reply claimed a verification policy for unauthorized orders that the KB does not state. Now says no specific guidance exists, escalates, and flags the KB gap. |
| pilot-rsp-0072 |  | No wording change. Flagged a KB gap: no hotline number or support hours in the KB. |

## Distribution

### Pilot v2 distribution (72 records)

**Intent x language**

| intent | bn | en | banglish | total |
|---|---|---|---|---|
| order_status | 3 | 3 | 3 | 9 |
| delivery_delay | 3 | 3 | 3 | 9 |
| refund_request | 3 | 3 | 3 | 9 |
| return_exchange | 3 | 3 | 3 | 9 |
| payment_failure | 3 | 3 | 3 | 9 |
| order_cancellation | 3 | 3 | 3 | 9 |
| product_inquiry | 3 | 3 | 3 | 9 |
| general_support | 3 | 3 | 3 | 9 |

**Reply type by intent**

| intent | answer | answer_with_handoff | clarify | abstain | total |
|---|---|---|---|---|---|
| order_status | 9 | 0 | 0 | 0 | 9 |
| delivery_delay | 7 | 2 | 0 | 0 | 9 |
| refund_request | 7 | 1 | 1 | 0 | 9 |
| return_exchange | 6 | 3 | 0 | 0 | 9 |
| payment_failure | 7 | 2 | 0 | 0 | 9 |
| order_cancellation | 9 | 0 | 0 | 0 | 9 |
| product_inquiry | 9 | 0 | 0 | 0 | 9 |
| general_support | 6 | 2 | 0 | 1 | 9 |

**Difficulty:** easy 24, hard 24, medium 24

**Case type:** ambiguous 9, missing_info 4, multi_intent 2, noisy 6, out_of_scope 3, standard 48

**Style tags:** abbreviation 3, account_security 1, angry 1, app_crash 1, bangla_digits 1, cod_edge 4, code_mixed 3, extra_issue 1, formal 1, kb_gap 5, lowercase_id 2, multi_issue 2, multi_question 1, no_apostrophe 1, no_punctuation 2, punctuation 3, slang 3, typo 3, very_short 5

**needs_support true:** 10 (delivery_delay 2, general_support 2, payment_failure 2, refund_request 1, return_exchange 3)

**Records with at least one entity:** 32; **with a distractor chunk:** 24

**Distinct messages:** 72 / 72; **distinct replies:** 72

**KB chunks never used as gold:** KB-02, KB-11, KB-26, KB-27

## Knowledge-base gaps found

- Account security / unauthorised orders: no KB procedure (replies escalate and say so).
- Wrong item reported after the 7-day window: KB silent.
- Hotline / support hours: KB has no phone number or hours.
- App problems (crash): no troubleshooting steps; only the Help section contact route.
- Colour/variant availability and product recommendations: not in the KB.

## Needs human review

- Bangla/Banglish naturalness. All 10 handoff records. All `kb_gap` records.
