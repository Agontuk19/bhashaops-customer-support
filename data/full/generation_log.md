# Full dataset generation log (v1)

Seed 20261220. Spec: `docs/generation_spec_v2.md`. Near-duplicate threshold 0.85. Up to 80 attempts per record.

Every candidate is validated before it is accepted. Rejected candidates are kept in `rejected_candidates.jsonl` with the reason; none are dropped silently.

| batch | requested | accepted | attempts | near-dup rejects | invalid rejects | failed slots | batch errors | batch warnings |
|---|---|---|---|---|---|---|---|---|
| train:order_status | 84 | 84 | 116 | 32 | 0  | 0  | 0 | 0  |
| train:delivery_delay | 84 | 84 | 94 | 10 | 0  | 0  | 0 | 0  |
| train:refund_request | 84 | 84 | 118 | 34 | 0  | 0  | 0 | 0  |
| train:return_exchange | 84 | 84 | 104 | 20 | 0  | 0  | 0 | 0  |
| train:payment_failure | 84 | 84 | 130 | 46 | 0  | 0  | 0 | 0  |
| train:order_cancellation | 84 | 84 | 138 | 54 | 0  | 0  | 0 | 0  |
| train:product_inquiry | 84 | 84 | 150 | 66 | 0  | 0  | 0 | 0  |
| train:general_support | 84 | 84 | 199 | 115 | 0  | 0  | 0 | 0  |
| test:order_status | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |
| test:delivery_delay | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |
| test:refund_request | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |
| test:return_exchange | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |
| test:payment_failure | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |
| test:order_cancellation | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |
| test:product_inquiry | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |
| test:general_support | 21 | 21 | 21 | 0 | 0  | 0  | 0 | 0  |

Totals: requested 840, accepted 840, attempts 1217, near-duplicate rejects 377, invalid rejects 0, failed slots 0.
