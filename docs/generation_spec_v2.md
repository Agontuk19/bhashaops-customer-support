# BhashaOps generation specification v2

Status: applies to `pilot_*_v2` and `data/full/*_v1`. Supersedes the schema and rules agreed in chat (there was no spec file before).
Source of truth for facts: `data/kb_v1.json` (44 chunks, approved). Nothing in a reply may go beyond it.

## 1. Files and records

| Artifact | Path |
|---|---|
| KB | `data/kb_v1.json` |
| Pilot v1 (kept unchanged) | `data/pilot/pilot_extraction_v1.jsonl`, `data/pilot/pilot_response_v1.jsonl` |
| Pilot v2 (corrected) | `data/pilot/pilot_extraction_v2.jsonl`, `data/pilot/pilot_response_v2.jsonl` |
| Full dataset | `data/full/{train,test}_extraction_v1.jsonl`, `data/full/{train,test}_response_v1.jsonl` |
| Code | `scripts/` (`validate_dataset.py`, `build_pilot_v2.py`, generator modules) |

**Extraction record** (Task 1: message to JSON). The model is trained to output only `label`.

```json
{"id": "...", "split": "pilot|train|test", "message": "...",
 "label": {"language": "bn|en|banglish", "intent": "<8 intents>",
           "entities": {"order_id": "BB########|null", "product": "str|null",
                        "payment_method": "bkash|nagad|card|cod|other|null", "amount_bdt": "int|null"},
           "search_query": "short English query"},
 "gold_kb_ids": ["KB-.."],
 "meta": {"difficulty": "easy|medium|hard",
          "case_type": "standard|ambiguous|multi_intent|missing_info|noisy|out_of_scope",
          "needs_support": true, "style_tags": [], "review_status": "unreviewed"}}
```

**Response record** (Task 2: message + retrieved context to reply).

```json
{"id": "...", "extraction_id": "...",
 "input": {"message": "...", "language": "..", "intent": "..", "entities": {..},
           "context": [{"id": "KB-..", "title": "..", "text": ".."}]},
 "reply": "...",
 "meta": {"reply_type": "answer|answer_with_handoff|clarify|abstain",
          "cites_kb_ids": [], "distractor_kb_ids": [], "difficulty": "..",
          "needs_support": true, "review_status": "unreviewed"}}
```

### Schema changes from the version approved in chat
1. `reply_type` gains one value, **`clarify`** (see 4.3). No new fields were added.
2. `cites_kb_ids` is now a strict subset of `gold_kb_ids`: the chunks the reply actually relies on. `gold_kb_ids` stays the full set that retrieval should return. In v1 the two were always equal.
3. `style_tags` (free-form list, already existed) now also carries `multi_issue`, `kb_gap`, `app_crash`, `account_security`, `cod_edge`.

## 2. Intents and tie-break rules

Intents: `order_status`, `delivery_delay`, `refund_request`, `return_exchange`, `payment_failure`, `order_cancellation`, `product_inquiry`, `general_support`. One primary intent per message.

1. Late or overdue (as the customer says it) is `delivery_delay`. Only asking where the order is, or when it will arrive, is `order_status`. We label what the customer says, never whether it is really late.
2. `return_exchange` = the customer wants to start a return or swap. `refund_request` = asks about money back (timing, not received, after a cancellation) without starting a return.
3. Money deducted with no order, or charged twice, is `payment_failure`. "Payment failed" on a COD order is also `payment_failure` (the reply uses KB-40).
4. Before delivery is `order_cancellation`. After delivery is `return_exchange`. Label the request, not whether policy allows it.
5. If one message contains a complaint and a requested action, the requested action is the intent. The complaint is still answered (rule R5).
6. Greetings, accounts, coupons, support contact, account security, disputes, and unclear or off-topic messages are `general_support`.
7. A question about a product before or without buying, including warranty, price, stock and variants, is `product_inquiry`. A defect on a delivered item is `return_exchange`.

## 3. Entity rules
- `order_id`: normalised to `BB` + 8 digits. The message may write `bb 10482931`, `#BB-10482931`, and so on.
- `product`: the customer's own words, only if present. `payment_method`: only if the message mentions it. `amount_bdt`: integer; Bangla digits and commas are converted (`২,৪০০` becomes 2400).
- Never invent an entity. Absent means `null`.
- `search_query`: short, clean English describing the need. It never contains entity values such as IDs.

## 4. Reply rules (hard rules: the validator enforces what a program can check)

**R1 No assumed eligibility.** A return, exchange, refund or cancellation condition is never treated as satisfied unless the customer confirmed it or the KB establishes it. If the customer's own words raise doubt (for example they tried the item on), say the condition must still be met.
**R2 No guaranteed outcomes.** Never promise a refund, replacement, approval or specific resolution unless the KB explicitly guarantees it. Allowed: "request Return/Exchange within 7 days; the support team verifies the claim".
**R3 Clarify ambiguity.** If essential information is missing, ask one focused question. Do not list several hypothetical scenarios.
**R4 Multiple issues.** Address every distinct issue in the message. If the KB has nothing for one of them, say so and route it to support. Tag `multi_issue`.
**R5 KB-grounded only.** No invented policies, product facts, prices, timelines, procedures, contact numbers or technical troubleshooting. Every number in a reply must appear in a cited chunk or in the customer's message.
**R6 Working days.** KB times are working days (KB-41: weekends and public holidays are not counted). Never equate customer-stated calendar days with working days. Any timeline range in a reply carries "working days" wording.
**R7 Refund timelines.** For returned items the clock starts when BazarBox receives the item (KB-30/31), not when the customer sends it. Do not imply a timeline has started unless receipt is confirmed. For cancelled prepaid orders KB-37 gives no start date, so state only the durations.
**R8 Support instructions are conditional unless a handoff case.** "If it still has not arrived after 3-5 working days, contact support" is an `answer`. Only the situations in 5.1 are an immediate handoff.
**R9 Abstain vs answer.** Pointing to the product page for live stock, price or details is a supported answer (KB-35/36). `abstain` is only for information the KB neither contains nor says where to find (phone number, support hours, product recommendations).
**R10 Security and unknown policy.** Do not invent account-security procedures. State that no specific guidance is available, route to support (KB-03 verification cases, KB-42 channel), and tag `kb_gap`.
**R11 Scope (KB-02).** The assistant cannot view or change orders, verify payments, or process cancellations, returns or refunds. It explains how the customer does it.
**R12 Language.** Reply in the customer's language style: Bangla script for `bn`, English for `en`, Romanised Bangla for `banglish`. Use "ক্যাশে" for physical cash in Bangla, because "নগদ" can also mean the Nagad wallet.

## 5. Metadata definitions

### 5.1 `needs_support` (true = immediate handoff to the human support team)
True only when one of these holds:
- **(a)** KB-03 verification cases: damaged item, wrong item or variant, charged twice, disputes, COD refund for a returned order (KB-39).
- **(b)** The customer's stated wait clearly exceeds the KB window (rule 6.1).
- **(c)** The message contains an issue the KB cannot help with (for example the app crashing, a possible unauthorised order). The reply says so and routes to support.

It is false when the reply only says what to do if something happens later, and when the customer merely asks how to contact support.

### 5.2 `reply_type`: decide in this order
1. `needs_support` is true: **`answer_with_handoff`**.
2. Essential information is missing and one question resolves it: **`clarify`** (`cites_kb_ids` is empty, the reply is one question).
3. The KB neither contains the requested information nor says where to find it: **`abstain`**. The reply says so and gives only a KB-supported next step (usually the KB-42 Help section).
4. Otherwise: **`answer`**.

Invariant checked by the validator: `needs_support == (reply_type == "answer_with_handoff")`.

### 5.3 `cites_kb_ids` vs `gold_kb_ids`
`gold_kb_ids` = chunks retrieval should return for this message (used to measure retrieval). `cites_kb_ids` = the subset the reply relies on. A clarify reply has `cites_kb_ids: []` and a non-empty `gold_kb_ids`.

## 6. Working-day arithmetic used by the generator and the audit
1. **Delivery delay and payment reversal.** Let `d` = calendar days the customer states. Minimum working days elapsed = `max(0, d - 2*ceil(d/7))` (two weekend days per week; public holidays would only reduce it further, so this is a generous estimate of working days). The wait "clearly exceeds" the window only if that minimum is greater than the window maximum: Dhaka 2, outside Dhaka 5, unknown location 5, payment reversal 5. Example: "10 days, unknown location" gives 6 and exceeds 5. "7 days" gives 5 and does not.
2. If the customer explicitly states working days (for example "5 কর্মদিবস") and the number exceeds the window, it exceeds.
3. **Refund not received after a return** is an immediate handoff only if the customer confirms BazarBox received the item **and** states working days since receipt greater than the window maximum (bKash/Nagad 5, card 10). "I returned it 12 days ago" is not enough.

Known limitation: a long public-holiday closure could make a wait that passes this test still be within the window. Replies keep the KB's "weekends and public holidays are not counted" wording, and never say the order *is* late.

## 7. Known KB gaps (replies must not fill these in; tag `kb_gap`)
Account security and unauthorised orders; wrong or damaged item reported after the 7-day window; support phone number, hotline and hours; app or website technical problems; product recommendations; colour and variant availability; delivery charges; the start date of the KB-37 cancellation refund clock.

## 8. Validation (`scripts/validate_dataset.py`)
Errors: JSON and schema, enums, `review_status == "unreviewed"`, KB ids exist, context text identical to KB, `cites ⊆ gold`, entities present in the message and none missing, language and script consistency, numbers and ranges in a reply must exist in cited chunks or the message, ranges need "working days" wording, guarantee and invented-procedure patterns, metadata invariants, `clarify` shape, `multi_issue`/`app_crash` coverage.
Warnings: assumed-eligibility wording, support mentioned without conditional wording while `needs_support` is false, working-days wording without the weekend note.
Duplicate checks: exact and near-duplicate messages (similarity 0.85 or higher) inside a split and between train and test.

What the validator cannot judge (needs a human): natural Bangla or Banglish, whether a cited chunk truly supports every sentence, tone, and subtle over-promising.

## 9. Full-dataset generation strategy
- **Scenario-based.** 7 scenarios per intent (56 total), each tied to KB chunks. A scenario defines the customer situation, entity slots, the reply building blocks (each block is tied to the KB ids that support it), and the support and reply-type logic. `cites_kb_ids` is computed from the blocks used, so it is correct by construction.
- **Balanced.** Per intent: 28 train and 7 test examples in each language (train 84 and test 21 per intent).
- **Held-out test phrasing.** Each scenario has 3 customer phrasings per language: 2 are train-only and 1 is test-only. Openers, closers and detail clauses are also split so the test set uses wording never seen in training.
- **Surface variation.** Order-id formats, Bangla or Western digits, amount formats, Banglish spelling variants, punctuation and casing noise, city and product pools.
- **Batches.** One batch per intent and split, validated individually. Rejected candidates (near-duplicates, validation errors) are written to a rejects file with reasons and are never silently dropped.

## 10. Honest limitations
- Customer messages are composed from hand-written phrasings and pools, so the set is more uniform than real customer text. Treat it as a controlled scaffold for the pipeline, to be extended with human-written and human-reviewed messages.
- Banglish replies use one consistent romanisation. Real users vary more.
- The automatic checks test structure and facts, not naturalness.
