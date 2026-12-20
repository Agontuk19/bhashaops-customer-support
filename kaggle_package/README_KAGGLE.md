# Running the extractor training on Kaggle (T4)

Why Kaggle: on this Mac one training run would take about 5 hours (measured: about 80 s per optimiser step of 8 examples). The full pipeline here is 5 trainings, so it needs the T4.

What the one command does (about 5 trainings and 7 evaluation passes, unattended):
1. train the extractor (LoRA) on the 560-record train split, 3 epochs, saving each epoch
2. evaluate each epoch on the 112 validation records and pick the best epoch on validation
3. train 4 fold models (each on 3/4 of the 672 records) and predict the held-out quarter, giving out-of-fold extractor output for all 672 records
4. zip the results

**The zip contains no test data.** The locked test set never leaves your Mac.

## Steps

1. kaggle.com -> Datasets -> New Dataset -> upload `bhashaops_extractor_pkg.zip` (keep it private). Name it `bhashaops-extractor-pkg`.
2. New Notebook. Right panel: Add Input -> your dataset. Session options: Accelerator = GPU T4, Internet = On (it downloads Qwen2.5-1.5B-Instruct from Hugging Face; this needs a verified phone number on the Kaggle account).
3. Paste these cells and run them one after another:

```python
# cell 1: copy the project out of the read-only input folder
import glob, os, shutil
src = os.path.dirname(glob.glob('/kaggle/input/*/scripts')[0])
shutil.copytree(src, '/kaggle/working/bhashaops', dirs_exist_ok=True)
os.chdir('/kaggle/working/bhashaops')
print(os.listdir('.'))
```

```python
# cell 2: libraries (needs transformers >= 4.56 and peft)
!pip install -q -U transformers peft accelerate
import torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))
```

```python
# cell 3: the whole pipeline (resumable: if the session stops, run this cell again)
!python scripts/kaggle_run_extractor.py
```

4. When it prints `DONE`, download `/kaggle/working/bhashaops/extractor_results.zip` (right panel -> Output). To keep it running without the browser open, use Save Version -> "Save & Run All (Commit)"; the zip then appears under the notebook's Output tab.
5. Put the zip in the project folder (`BhashaOps/extractor_results.zip`) and tell Claude; it unpacks it and continues with Step 4b (rebuilding the reply data) and the one-time test evaluation.

## Notes and honest limits

- Not tested on a T4: the pipeline was smoke-tested on the Mac with tiny settings (1 optimiser step per run) to check the plumbing. T4 speed, memory with `--micro-batch 4`, and the time are unmeasured. If it runs out of memory, run cell 3 as `!python scripts/kaggle_run_extractor.py --micro-batch 2 --grad-accum 4` (same effective batch of 8).
- My estimate is 45-90 minutes in total; Kaggle gives about 30 GPU hours a week.
- If `pip install -U transformers` is refused by Kaggle's torch version, skip it and keep Kaggle's own transformers; it must be >= 4.56.
- Randomness: seed 0 everywhere; a rerun on different hardware can give slightly different numbers.
