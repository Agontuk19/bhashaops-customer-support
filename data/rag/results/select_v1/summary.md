# Retrieval results (train (train+val, 672), n=672)

| retriever | query | recall@1 | recall@3 | recall@5 | recall@8 | full_gold@5 | hit@5 | cites_recall@5 | cites_full@5 | recall_excl_KB41@5 | mrr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | message | 0.1512 | 0.2615 | 0.3333 | 0.4254 | 0.1652 | 0.5863 | 0.3421 | 0.1836 | 0.3616 | 0.4029 |
| bm25 | query | 0.4087 | 0.5509 | 0.6406 | 0.6928 | 0.3348 | 0.9688 | 0.6581 | 0.3657 | 0.7051 | 0.8544 |
| bm25 | both | 0.389 | 0.5506 | 0.6242 | 0.6933 | 0.3304 | 0.9479 | 0.6422 | 0.3611 | 0.6851 | 0.8382 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | message | 0.1816 | 0.3373 | 0.4214 | 0.5101 | 0.2173 | 0.6726 | 0.4293 | 0.233 | 0.4615 | 0.48 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | query | 0.3657 | 0.5676 | 0.6538 | 0.7265 | 0.3631 | 0.9435 | 0.6719 | 0.3951 | 0.7253 | 0.8202 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | both | 0.3532 | 0.5546 | 0.6593 | 0.7369 | 0.3631 | 0.9405 | 0.6783 | 0.3935 | 0.7302 | 0.7884 |
| intfloat/multilingual-e5-small | message | 0.2333 | 0.3718 | 0.4626 | 0.5522 | 0.2351 | 0.7649 | 0.4568 | 0.2423 | 0.4994 | 0.5676 |
| intfloat/multilingual-e5-small | query | 0.4104 | 0.532 | 0.5913 | 0.6694 | 0.2827 | 0.9554 | 0.6009 | 0.3117 | 0.6475 | 0.8665 |
| intfloat/multilingual-e5-small | both | 0.3712 | 0.5214 | 0.5977 | 0.6815 | 0.3244 | 0.9182 | 0.6065 | 0.3441 | 0.6557 | 0.8067 |
| intfloat/multilingual-e5-base | message | 0.2461 | 0.408 | 0.4819 | 0.5777 | 0.2574 | 0.7664 | 0.4928 | 0.2778 | 0.5237 | 0.5879 |
| intfloat/multilingual-e5-base | query | 0.4092 | 0.5342 | 0.6157 | 0.708 | 0.3378 | 0.8943 | 0.6385 | 0.3688 | 0.6712 | 0.8492 |
| intfloat/multilingual-e5-base | both | 0.3674 | 0.5356 | 0.6245 | 0.6967 | 0.3452 | 0.9211 | 0.6412 | 0.3688 | 0.6861 | 0.7887 |
