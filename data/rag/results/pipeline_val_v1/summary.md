# Retrieval design comparison (val, n=112, embedder `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)

| design | gold recall | all gold present | cites recall | all cites present | precision | avg chunks | avg tokens |
|---|---|---|---|---|---|---|---|
| dense k5 +rule / oracle | 0.7257 | 0.4821 | 0.7403 | 0.5185 | 0.3265 | 5.6 | 209 |
| dense k8 +rule / oracle | 0.8006 | 0.5893 | 0.8179 | 0.6296 | 0.2336 | 8.8 | 333 |
| intent-pool + dense k5 +rule / oracle | 0.9018 | 0.7411 | 0.9228 | 0.787 | 0.4301 | 5.3 | 193 |
| intent-pool all (no k cut) / oracle | 1.0 | 1.0 | 1.0 | 1.0 | 0.3514 | 7.9 | 286 |
| dense k5 +rule / message-only | 0.4307 | 0.2143 | 0.4373 | 0.2222 | 0.1952 | 5.5 | 202 |
| dense k8 +rule / message-only | 0.5134 | 0.2946 | 0.5278 | 0.3148 | 0.1545 | 8.7 | 321 |
| whole KB (44 chunks) | 1.0 | 1.0 | 1.0 | 1.0 | 0.0597 | 44.0 | 1609 |

By language, share of records with ALL gold chunks present:

| design | bn | en | banglish |
|---|---|---|---|
| dense k5 +rule / oracle | 0.4474 | 0.6316 | 0.3611 |
| dense k8 +rule / oracle | 0.5526 | 0.6842 | 0.5278 |
| intent-pool + dense k5 +rule / oracle | 0.7632 | 0.7632 | 0.6944 |
| intent-pool all (no k cut) / oracle | 1.0 | 1.0 | 1.0 |
| dense k5 +rule / message-only | 0.0263 | 0.4474 | 0.1667 |
| dense k8 +rule / message-only | 0.0263 | 0.6053 | 0.25 |
| whole KB (44 chunks) | 1.0 | 1.0 | 1.0 |
