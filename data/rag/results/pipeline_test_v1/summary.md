# Retrieval design comparison (test, n=168, embedder `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)

| design | gold recall | all gold present | cites recall | all cites present | precision | avg chunks | avg tokens |
|---|---|---|---|---|---|---|---|
| dense k5 +rule / oracle | 0.7655 | 0.5119 | 0.7785 | 0.537 | 0.327 | 5.6 | 210 |
| dense k8 +rule / oracle | 0.8378 | 0.631 | 0.8472 | 0.6481 | 0.2316 | 8.9 | 339 |
| intent-pool + dense k5 +rule / oracle | 0.8881 | 0.7381 | 0.9086 | 0.7716 | 0.4234 | 5.2 | 190 |
| intent-pool all (no k cut) / oracle | 1.0 | 1.0 | 1.0 | 1.0 | 0.3498 | 7.9 | 286 |
| dense k5 +rule / message-only | 0.4955 | 0.3036 | 0.5036 | 0.321 | 0.2065 | 5.5 | 204 |
| dense k8 +rule / message-only | 0.5738 | 0.3631 | 0.5848 | 0.3827 | 0.1566 | 8.7 | 327 |
| dense k5 +rule / predicted | 0.5741 | 0.3869 | 0.583 | 0.4074 | 0.2367 | 5.6 | 207 |
| dense k8 +rule / predicted | 0.6507 | 0.4464 | 0.6573 | 0.4691 | 0.1775 | 8.8 | 332 |
| intent-pool + dense k5 +rule / predicted | 0.6638 | 0.5119 | 0.6709 | 0.5309 | 0.3099 | 5.1 | 183 |
| whole KB (44 chunks) | 1.0 | 1.0 | 1.0 | 1.0 | 0.0594 | 44.0 | 1609 |

By language, share of records with ALL gold chunks present:

| design | bn | en | banglish |
|---|---|---|---|
| dense k5 +rule / oracle | 0.4464 | 0.5536 | 0.5357 |
| dense k8 +rule / oracle | 0.5893 | 0.625 | 0.6786 |
| intent-pool + dense k5 +rule / oracle | 0.7143 | 0.7679 | 0.7321 |
| intent-pool all (no k cut) / oracle | 1.0 | 1.0 | 1.0 |
| dense k5 +rule / message-only | 0.125 | 0.4107 | 0.375 |
| dense k8 +rule / message-only | 0.1786 | 0.5357 | 0.375 |
| dense k5 +rule / predicted | 0.2143 | 0.4643 | 0.4821 |
| dense k8 +rule / predicted | 0.3036 | 0.5357 | 0.5 |
| intent-pool + dense k5 +rule / predicted | 0.4286 | 0.625 | 0.4821 |
| whole KB (44 chunks) | 1.0 | 1.0 | 1.0 |
