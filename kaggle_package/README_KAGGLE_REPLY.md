# Kaggle: reply model (Task 2) training

Same setup as the extractor run (T4 GPU, Internet on). Dataset to upload: `bhashaops_reply_pkg.zip` (no test data), name it `bhashaops-reply-pkg`.
New notebook, add that dataset as input, then run these cells.

```python
# cell 1
import glob, os, shutil, zipfile
hits = glob.glob('/kaggle/input/**/kaggle_run_reply.py', recursive=True)
if hits:
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), '/kaggle/working/bhashaops', dirs_exist_ok=True)
else:
    z = glob.glob('/kaggle/input/**/*.zip', recursive=True); os.makedirs('/kaggle/working/bhashaops', exist_ok=True)
    zipfile.ZipFile(z[0]).extractall('/kaggle/working/bhashaops')
os.chdir('/kaggle/working/bhashaops'); print(os.path.exists('scripts/kaggle_run_reply.py'))
```
```python
# cell 2 (only if your last run needed it; the extractor run worked with Kaggle's pip install of transformers peft accelerate)
!pip install -q -U transformers peft accelerate
```
(After cell 2: Run -> Restart session, then re-run cell 1 only, so torch is not half-loaded.)
```python
# cell 3: whole pipeline, resumable
!python scripts/kaggle_run_reply.py
```
It scores the untrained model on validation, trains 3 epochs on 530 records, scores each epoch, picks the best on validation, and writes `reply_results.zip`.
Out of memory? `!python scripts/kaggle_run_reply.py --eval-batch 4`. Expect roughly 30-60 min (untested on T4).
Download `reply_results.zip` into the project folder and tell Claude.
