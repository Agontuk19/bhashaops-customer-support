# Reply model (Task 2) LoRA training (Step 6) - validation results

Trained on a Kaggle T4 (24 min). Data: 530 train records whose RAG context (built from out-of-fold extractor output) holds every cited chunk. Same LoRA setup as the extractor (r16/alpha32, lr 2e-4, 3 epochs, effective batch 8), max length 2560. Locked test NOT used. Max generation length raised to 768 tokens (75 of 175 Bangla training replies exceed 256 tokens).

Validation (112 records, same retrieved context for all rows):
| model | clean | behaviour ok | strict pass | strict pass by language (banglish / bn / en) |
|---|---|---|---|---|
| untrained base | 0.527 | 0.482 | 0.259 [0.18-0.34] | 0.00 / 0.29 / 0.47 |
| epoch 1 | 0.786 | 0.634 | 0.527 | 0.42 / 0.53 / 0.63 |
| **epoch 2 (chosen)** | 0.759 | 0.813 | **0.643 [0.55-0.73]** | 0.42 / 0.71 / 0.79 |
| epoch 3 | 0.750 | 0.795 | 0.616 | 0.47 / 0.68 / 0.68 |
Epoch chosen by the preset rule (highest validation strict pass). Epochs 2 and 3 are within noise.
Limits: the "extracted fields" block in the prompts contains gold values; Banglish is still the weakest language; the rule-based scorer is not a human judge.
