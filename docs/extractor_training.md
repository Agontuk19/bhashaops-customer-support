# Extractor (Task 1) LoRA training: design (Step 5)

Status: **trained on a Kaggle T4 (about 15 min for the main run) and results installed.** Test set not yet evaluated.

## Why the extractor goes first
The reply model's context comes from the extractor's predicted intent (Step 4: coverage of needed chunks equals intent accuracy, 100% when the intent is right and 32% when wrong). The untrained extractor guesses the intent 70.5% of the time. Training it first lets us rebuild the reply data from realistic, much better predictions, and gives the Task 1 result itself.

## Base model
`Qwen/Qwen2.5-1.5B-Instruct`, the model of the original project brief and of the Step 1 baseline, so the numbers stay comparable. It is a parameter of every script (`--model`), nothing else depends on it. Not re-decided here: if you want to compare another model (for example Qwen2.5-3B), the same pipeline runs with `--model`, but the baseline must be re-run for it.

## What is trained
LoRA (rank 16, alpha 32, dropout 0.05) on all attention and MLP projection matrices: 18.5 M trainable parameters, 1.18% of the model; the base weights stay frozen. Learning rate 2e-4 with 5% warm-up then cosine decay, effective batch 8 (4 x 2 on the T4), max length 1,024 tokens, seed 0, 3 epochs, gradient checkpointing.
**Assistant-only loss:** the loss covers only the answer JSON and the end-of-turn token. About 92% of every sequence (the fixed instructions and the message) is masked. Verified on all 560 records: the trained tokens decode to exactly the gold answer plus `<|im_end|>`.
Plain PyTorch loop (`scripts/train_lora.py`) with PEFT instead of TRL: fewer moving parts, version-independent, and easy to read.

## Protocol (no test data anywhere)
1. **Main run:** train on the 560 train-split records; save an adapter after each epoch.
2. **Epoch choice:** score each epoch on the 112 validation records (full exact match); pick the best, ties to the earlier epoch. Only this one choice is made; hyper-parameters are not tuned further.
3. **Out-of-fold predictions:** 4 folds over all 672 records (`data/sft/folds_v1.json`). A fold holds out whole (scenario, language, phrasing) groups, and the two phrasings of one scenario-language pair go to different folds, so every training part still sees each scenario in each language, and a held-out record is a new phrasing of a known scenario (the same condition as the test set). Each fold model trains on the other 504 records and predicts its 168. The result is extractor output for all 672 records that never comes from a model that saw that record.
4. **Then:** rebuild the reply data with `build_rag_reply_data.py --extractor-run extractor_oof_v1`; run the **locked test set once** with the chosen adapter via `run_eval.py --adapter` and compare with the Step 1 baseline.

## Honest limits
- Fold models are trained on 504 records, the final one on 560, so out-of-fold predictions are slightly pessimistic.
- The scenario-based data means validation and test measure new phrasings of seen scenarios, not new situations; high scores will not mean production readiness.
- The Mac measurement: 1 optimiser step (8 examples) about 80 s, so about 5 h per run. T4 speed and memory with micro-batch 4 are estimates, not measurements.
- The smoke test (1 step per run, 4 evaluation records) checked only the plumbing.

## Files
`scripts/train_lora.py`, `scripts/eval_adapter.py`, `scripts/make_folds.py`, `scripts/kaggle_run_extractor.py`, `scripts/make_kaggle_package.py`, `data/sft/folds_v1.json`, `kaggle_package/bhashaops_extractor_pkg.zip` (12 files, 0.1 MB, no test data), `kaggle_package/README_KAGGLE.md`. Requirements: `peft` and `accelerate` were added to the local `.venv`.

## Results (validation and out-of-fold only; locked test untouched)
Validation exact match by epoch (112 records): epoch 1 **0.795**, epoch 2 0.768, epoch 3 0.777 -> epoch 1 chosen by the preset rule (differences are 1-3 records, so within noise; training loss is near 0 by epoch 3, i.e. the model memorises). Fold models were therefore trained for 1 epoch.
Validation epoch 1: JSON valid 1.0, schema valid 1.0, language 1.0, intent 0.866, entities 0.920. Weakest: general_support intent 0.64, product_inquiry entities 0.57.
Out-of-fold (all 672): intent 0.890, entities 0.952, exact match 0.853 (folds 0.80-0.90). Untrained baseline on the test set was intent 0.679 / exact 0.262 (different set, so only indicative).

## Reply data rebuilt from out-of-fold predictions
Run `extractor_oof_v1`; 13/13 validation checks pass. Cited-chunk coverage: 0.931 overall (was 0.799), validation 0.861 (honest), train covered 530 of 560 (was 453), uncovered 30. The Step 4 outputs from the untrained extractor are preserved in `data/sft/step4_baseline_extractor_v1/`; the standard `*_rag_*_v1` files now hold the new build. Only the epoch-1 adapter of the main run was kept in the download.

## Test result of the extractor (locked test, 168 records, run once, epoch-1 adapter)
Intent 0.887, entities 0.941, schema valid 0.994, language 0.994, **exact match 0.857** (untrained baseline 0.262). Run was interrupted once by memory thrashing and resumed without regenerating anything: `data/eval/extractor_lora_v1_epoch1_test/INTERRUPTION_NOTE.md`.
