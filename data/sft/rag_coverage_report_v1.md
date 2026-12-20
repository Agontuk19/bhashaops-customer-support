# RAG reply-data coverage report v1

Context version `rag_ctx_v1`; extractor output from run `extractor_oof_v1` (see the extractor run's config; prompt_v1); retriever `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; intent pools built from the 560-record train split only.

## Processed

- Records processed: 672 (train 560, validation 112). Test records processed: 0.
- Intent-pool retrieval: 665 (99.0%). Whole-KB fallback: 7 (1.0%).
- Extractor intent accuracy on these records: 0.890 (valid intent: 99.0%).
- Average context: 297 tokens, 8.2 chunks. Full prompt tokens: median 762, p95 1101, max 2275.

## Coverage of the chunks the reply needs

'Gold' = all chunks retrieval should return; 'cited' = the chunks the gold reply actually relies on. Gold information is used only here, for measurement.

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| ALL | 672 | 0.938 | 0.930 | 0.931 | 8.2 | 297 | 781 |
| train split (pools built from these: in-sample, optimistic) | 560 | 0.953 | 0.946 | 0.944 | 8.1 | 293 | 778 |
| validation split (honest estimate) | 112 | 0.864 | 0.848 | 0.861 | 8.7 | 314 | 799 |

### By language

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| banglish | 224 | 0.890 | 0.884 | 0.889 | 8.0 | 290 | 715 |
| bn | 224 | 0.955 | 0.946 | 0.944 | 8.3 | 302 | 926 |
| en | 224 | 0.969 | 0.960 | 0.958 | 8.2 | 299 | 703 |

### By retrieval path

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| intent_pool | 665 | 0.937 | 0.929 | 0.930 | 7.8 | 283 | 767 |
| whole_kb_fallback | 7 | 1.000 | 1.000 | 1.000 | 44.0 | 1609 | 2106 |

### By gold intent

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| delivery_delay | 84 | 0.988 | 0.976 | 0.976 | 7.1 | 248 | 803 |
| general_support | 84 | 0.821 | 0.821 | 0.821 | 8.6 | 315 | 743 |
| order_cancellation | 84 | 0.927 | 0.893 | 0.893 | 10.0 | 372 | 879 |
| order_status | 84 | 1.000 | 1.000 | 1.000 | 8.3 | 302 | 779 |
| payment_failure | 84 | 0.944 | 0.929 | 0.917 | 10.0 | 366 | 866 |
| product_inquiry | 84 | 1.000 | 1.000 | 1.000 | 3.0 | 71 | 482 |
| refund_request | 84 | 0.917 | 0.917 | 0.931 | 9.9 | 407 | 905 |
| return_exchange | 84 | 0.905 | 0.905 | 0.905 | 8.5 | 294 | 793 |

### By reply type

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| abstain | 24 | 0.958 | 0.958 | 0.958 | 4.8 | 157 | 583 |
| answer | 485 | 0.947 | 0.938 | 0.938 | 8.0 | 288 | 761 |
| answer_with_handoff | 139 | 0.907 | 0.899 | 0.899 | 9.1 | 335 | 887 |
| clarify | 24 | 0.917 | 0.917 | n/a (no cited chunks) | 10.0 | 386 | 783 |

### By whether the extractor's intent was right

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| intent correct | 598 | 1.000 | 1.000 | 1.000 | 7.8 | 283 | 768 |
| intent wrong/invalid | 74 | 0.435 | 0.365 | 0.375 | 11.2 | 409 | 891 |

### Validation split by language (honest estimate)

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| banglish | 36 | 0.694 | 0.667 | 0.706 | 8.9 | 322 | 744 |
| bn | 38 | 0.974 | 0.974 | 0.974 | 7.5 | 267 | 890 |
| en | 38 | 0.914 | 0.895 | 0.889 | 9.7 | 353 | 760 |

## Where cited chunks are missing

- Records whose context lacks at least one cited chunk: 45 of 672 (6.7%); train 30 of 560, validation 15 of 112.
- Cause: wrong or invalid intent 45.
- Most often missing cited chunks: KB-18 (9), KB-20 (6), KB-22 (6), KB-13 (5), KB-14 (5), KB-42 (5), KB-29 (4), KB-16 (4).
- Full list: `data/sft/rag_context_misses_v1.jsonl` (47 records, includes records missing only non-cited gold chunks).

Examples (first 8 records with a missing cited chunk):

| id | lang | gold intent | predicted intent | path | missing cited | message |
|---|---|---|---|---|---|---|
| train-rsp-0142 | banglish | delivery_delay | order_cancellation | intent_pool | KB-10 | gotokal ordar dilam tobuo pai nei. kono somossha hoyeche |
| train-rsp-0144 | banglish | delivery_delay | payment_failure | intent_pool | KB-04, KB-05, KB-06, KB-10 | gotokal order dilam tobuo pai nai. kono somossha hoyeche? ordar no bb9 |
| train-rsp-0177 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-32, KB-41 | assalamu alaikum, return kora product er taka kobe pabo |
| train-rsp-0179 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-30, KB-41 | apu, return kora product er tk kobe pabo? nagad diye payment korechila |
| train-rsp-0216 | banglish | refund_request | return_exchange | intent_pool | KB-31, KB-33, KB-41 | amr return product BazarBox e pouchaise 12 working day er beshi hoe ge |
| train-rsp-0238 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-39 | cash on delivery te niyechilam, product fert diyechi. tk kibhabe fert  |
| train-rsp-0240 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-39 | cash on delivery te niyechilam, product ferot diyechi. taka kivabe fer |
| train-rsp-0286 | banglish | return_exchange | product_inquiry | intent_pool | KB-20, KB-22, KB-24 | smartwatch ta bhanga ashche, ekhon ki korbo? plz help |

## Files

- `train_response_rag_chat_v1.jsonl` (560), `val_response_rag_chat_v1.jsonl` (112): all records, each with coverage flags.
- `train_response_rag_covered_chat_v1.jsonl` (530): train records whose context contains every cited chunk.
- `train_response_rag_uncovered_v1.jsonl` (30): the other train records, kept for inspection, not dropped.
