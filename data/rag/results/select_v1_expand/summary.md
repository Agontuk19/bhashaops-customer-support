# Retrieval results (train (train+val, 672), n=672, KB-41 rule: on)

| retriever | query | recall@1 | recall@3 | recall@5 | recall@8 | full_gold@5 | hit@5 | cites_recall@5 | cites_full@5 | recall_excl_KB41@5 | mrr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | message | 0.1784 | 0.3035 | 0.4167 | 0.5092 | 0.1875 | 0.683 | 0.4286 | 0.2068 | 0.3616 | 0.4029 |
| bm25 | query | 0.4757 | 0.6418 | 0.7295 | 0.7694 | 0.4583 | 0.9732 | 0.7503 | 0.4938 | 0.7051 | 0.8544 |
| bm25 | both | 0.457 | 0.6388 | 0.7131 | 0.7748 | 0.4405 | 0.9613 | 0.7344 | 0.4753 | 0.6851 | 0.8382 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | message | 0.2068 | 0.3924 | 0.4956 | 0.5929 | 0.2738 | 0.7411 | 0.5062 | 0.2917 | 0.4615 | 0.48 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | query | 0.4304 | 0.644 | 0.7447 | 0.8186 | 0.4955 | 0.9435 | 0.7661 | 0.5324 | 0.7253 | 0.8202 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | both | 0.4131 | 0.6361 | 0.7503 | 0.8281 | 0.5119 | 0.9449 | 0.7727 | 0.5478 | 0.7302 | 0.7884 |
| intfloat/multilingual-e5-small | message | 0.2599 | 0.4206 | 0.5235 | 0.6255 | 0.2783 | 0.8095 | 0.52 | 0.287 | 0.4994 | 0.5676 |
| intfloat/multilingual-e5-small | query | 0.4814 | 0.6229 | 0.6851 | 0.7632 | 0.3304 | 0.9658 | 0.6981 | 0.3611 | 0.6475 | 0.8665 |
| intfloat/multilingual-e5-small | both | 0.4344 | 0.5991 | 0.6827 | 0.7687 | 0.4033 | 0.9345 | 0.6946 | 0.4259 | 0.6557 | 0.8067 |
| intfloat/multilingual-e5-base | message | 0.2675 | 0.4619 | 0.5499 | 0.6588 | 0.308 | 0.8095 | 0.5633 | 0.3302 | 0.5237 | 0.5879 |
| intfloat/multilingual-e5-base | query | 0.4743 | 0.6188 | 0.7077 | 0.8017 | 0.4092 | 0.9449 | 0.734 | 0.4429 | 0.6712 | 0.8492 |
| intfloat/multilingual-e5-base | both | 0.426 | 0.6071 | 0.7042 | 0.7847 | 0.4539 | 0.9375 | 0.7239 | 0.4815 | 0.6861 | 0.7887 |
