# RAG reply-data coverage report v1

Context version `rag_ctx_v1`; extractor output from run `extractor_baseline_train_v1` (the UNTRAINED base model, prompt_v1); retriever `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; intent pools built from the 560-record train split only.

## Processed

- Records processed: 672 (train 560, validation 112). Test records processed: 0.
- Intent-pool retrieval: 659 (98.1%). Whole-KB fallback: 13 (1.9%).
- Extractor intent accuracy on these records: 0.705 (valid intent: 98.1%).
- Average context: 299 tokens, 8.3 chunks. Full prompt tokens: median 761, p95 1149, max 2243.

## Coverage of the chunks the reply needs

'Gold' = all chunks retrieval should return; 'cited' = the chunks the gold reply actually relies on. Gold information is used only here, for measurement.

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| ALL | 672 | 0.811 | 0.799 | 0.799 | 8.3 | 299 | 783 |
| train split (pools built from these: in-sample, optimistic) | 560 | 0.814 | 0.804 | 0.802 | 8.3 | 298 | 783 |
| validation split (honest estimate) | 112 | 0.795 | 0.777 | 0.787 | 8.3 | 302 | 787 |

### By language

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| banglish | 224 | 0.826 | 0.821 | 0.824 | 7.9 | 283 | 708 |
| bn | 224 | 0.677 | 0.652 | 0.653 | 8.8 | 319 | 943 |
| en | 224 | 0.930 | 0.924 | 0.921 | 8.1 | 294 | 699 |

### By retrieval path

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| intent_pool | 659 | 0.807 | 0.795 | 0.795 | 7.6 | 273 | 758 |
| whole_kb_fallback | 13 | 1.000 | 1.000 | 1.000 | 44.0 | 1609 | 2084 |

### By gold intent

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| delivery_delay | 84 | 0.979 | 0.964 | 0.964 | 7.0 | 247 | 802 |
| general_support | 84 | 0.655 | 0.655 | 0.655 | 10.4 | 371 | 800 |
| order_cancellation | 84 | 0.799 | 0.750 | 0.750 | 9.9 | 368 | 875 |
| order_status | 84 | 1.000 | 1.000 | 1.000 | 7.9 | 289 | 765 |
| payment_failure | 84 | 0.835 | 0.810 | 0.819 | 10.1 | 371 | 870 |
| product_inquiry | 84 | 0.940 | 0.940 | 0.940 | 4.2 | 120 | 531 |
| refund_request | 84 | 0.720 | 0.714 | 0.694 | 9.6 | 379 | 878 |
| return_exchange | 84 | 0.560 | 0.560 | 0.560 | 7.2 | 246 | 745 |

### By reply type

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| abstain | 24 | 0.958 | 0.958 | 0.958 | 6.4 | 213 | 640 |
| answer | 485 | 0.836 | 0.823 | 0.823 | 8.2 | 295 | 767 |
| answer_with_handoff | 139 | 0.700 | 0.691 | 0.691 | 8.7 | 320 | 871 |
| clarify | 24 | 0.792 | 0.792 | n/a (no cited chunks) | 8.9 | 342 | 740 |

### By whether the extractor's intent was right

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| intent correct | 474 | 1.000 | 1.000 | 1.000 | 7.7 | 280 | 742 |
| intent wrong/invalid | 198 | 0.359 | 0.318 | 0.326 | 9.6 | 345 | 883 |

### Validation split by language (honest estimate)

| group | n | gold recall | all gold present | all cited present | avg chunks | avg context tokens | avg prompt tokens |
|---|---|---|---|---|---|---|---|
| banglish | 36 | 0.722 | 0.722 | 0.765 | 7.6 | 269 | 691 |
| bn | 38 | 0.743 | 0.711 | 0.711 | 8.5 | 309 | 932 |
| en | 38 | 0.914 | 0.895 | 0.889 | 8.9 | 325 | 732 |

## Where cited chunks are missing

- Records whose context lacks at least one cited chunk: 130 of 672 (19.3%); train 107 of 560, validation 23 of 112.
- Cause: wrong or invalid intent 130.
- Most often missing cited chunks: KB-20 (33), KB-22 (33), KB-41 (17), KB-18 (17), KB-21 (14), KB-17 (14), KB-29 (13), KB-33 (12).
- Full list: `data/sft/rag_context_misses_v1.jsonl` (135 records, includes records missing only non-cited gold chunks).

Examples (first 8 records with a missing cited chunk):

| id | lang | gold intent | predicted intent | path | missing cited | message |
|---|---|---|---|---|---|---|
| train-rsp-0134 | bn | delivery_delay | refund_request | intent_pool | KB-04, KB-05, KB-06, KB-10 | গতকাল অর্ডার দিয়েছি তবুও পাইনি। কোনো সমস্যা হয়েছে? প্লিজ হেল্প করুন। |
| train-rsp-0136 | bn | delivery_delay | refund_request | intent_pool | KB-05, KB-06, KB-10 | গতকাল অর্ডার দিয়েছি তবুও পাইনি। কোনো সমস্যা হয়েছে? চট্টগ্রাম এর ঠিকা |
| train-rsp-0143 | banglish | delivery_delay | order_cancellation | intent_pool | KB-10 | gotokal order korsi, ekhono ashe nai. eto deri keno? amar order #BB848 |
| train-rsp-0171 | bn | refund_request | product_inquiry | intent_pool | KB-29, KB-32, KB-41 | আসসালামু আলাইকুম, ফেরত দেওয়া পণ্যের টাকা কবে পাব? |
| train-rsp-0177 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-32, KB-41 | assalamu alaikum, return kora product er taka kobe pabo |
| train-rsp-0178 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-32, KB-41 | vai, return er por refund pete koto din lage?? |
| train-rsp-0179 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-30, KB-41 | apu, return kora product er tk kobe pabo? nagad diye payment korechila |
| train-rsp-0180 | banglish | refund_request | return_exchange | intent_pool | KB-29, KB-30, KB-41 | return er por refund pete koto din lage? bkash diye tk diyechi. dhonno |

## Files

- `train_response_rag_chat_v1.jsonl` (560), `val_response_rag_chat_v1.jsonl` (112): all records, each with coverage flags.
- `train_response_rag_covered_chat_v1.jsonl` (453): train records whose context contains every cited chunk.
- `train_response_rag_uncovered_v1.jsonl` (107): the other train records, kept for inspection, not dropped.
