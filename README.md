# BhashaOps

A Bangla / English / Banglish (romanised Bangla) customer-support assistant for **BazarBox**, a *fictional* Bangladeshi e-commerce company. It is a learning project about building and evaluating a small open-weight LLM system end to end: synthetic data, a held-out test set, retrieval, LoRA fine-tuning, honest evaluation and a small chat UI.

## What it does

One base model (`Qwen/Qwen2.5-1.5B-Instruct`) with two LoRA adapters handles two tasks:

```
customer message
   |  Task 1: extractor (LoRA #1)  ->  language, intent, entities, search query (JSON)
   v
retrieval (MiniLM + FAISS, intent pool + whole-KB fallback)  ->  knowledge-base chunks
   |  Task 2: reply model (LoRA #2) ->  grounded reply in the customer's language
   v
reply
```

- 8 intents: order status, delivery delay, refund, return/exchange, payment failure, cancellation, product inquiry, general support.
- 4 reply behaviours: answer, answer with handoff to human support, ask a clarifying question, abstain.
- Knowledge base: 44 short chunks (`data/kb_v1.json`).

## Results

All test numbers are on a **locked 168-record test set** (checksums in `data/full/test_checksums.sha256`), each evaluated once and never used for tuning. Intervals are 95% bootstrap CIs.

**Task 1: extraction** (message -> JSON)

| | untrained base model | with LoRA |
|---|---|---|
| schema valid | 0.345 | **0.994** |
| language accuracy | 0.524 | **0.994** |
| intent accuracy | 0.679 | **0.887** |
| entities exact | 0.589 | **0.941** |
| **full exact match** | 0.262 | **0.857** |

**Full pipeline** (trained extractor -> retrieval from its predictions -> reply model)

| | untrained base model* | full pipeline |
|---|---|---|
| clean (no rule violations) | 0.494 | **0.810** |
| behaviour correct | 0.536 | **0.827** |
| **strict pass** | 0.292 | **0.708** (CI 0.64-0.77) |

Strict pass by language: English 0.857, Bangla 0.679, Banglish 0.589. Banglish is the weakest.

\* The baseline got *oracle* (hand-picked) context and a 256-token generation cap, which truncates long Bangla replies, so its Bangla number is unfairly low. The pipeline got retrieved context and a 768-token cap. Details in `docs/reply_training.md`.

Scoring is rule-based (language, unsupported numbers/ranges, "working days", guarantees, handoff/clarify/abstain behaviour), not a human judgement. See `docs/evaluation_methodology.md`.

## Quick start (run the chat UI)

Requires Python 3.13 (other recent versions probably work; not tested) and about 6 GB free RAM. Developed on an Apple M2 with 8 GB; CUDA and CPU are auto-detected.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app/server.py          # wait for "Ready", then open http://127.0.0.1:8000
```

The base model (about 3 GB) and the embedding model download automatically from Hugging Face on first run. The two trained adapters are in this repo (`data/adapters/`, about 70 MB each). Expect roughly 10-30 s per reply on a laptop; the first start takes about 40 s.
A Gradio version of the page is also available: `.venv/bin/python app/demo.py` (port 7860). See `app/README.md`.

On macOS, scripts set `OMP_NUM_THREADS=1` before importing torch/faiss; without it the combination can segfault.

## Reproduce things

```bash
python3 scripts/test_eval.py                           # scorer self-checks (no model needed)
(cd data/full && shasum -a 256 -c test_checksums.sha256)   # verify the locked test set is unchanged
.venv/bin/python scripts/validate_rag_chat_data.py     # 13 consistency checks on the reply-training data
```

Training used a free Kaggle T4 (`kaggle_package/README_KAGGLE.md`, `README_KAGGLE_REPLY.md`; the zips are rebuilt with `scripts/make_kaggle_package.py`). Re-running the locked-test evaluations is possible (`scripts/run_eval.py`, `scripts/run_pipeline_test.py`) but those numbers are already recorded in `data/eval/`; please treat the test set as spent if you intend to tune anything.

## Repository layout

| path | what |
|---|---|
| `app/` | chat UI: FastAPI server + plain HTML/CSS/JS front end (`server.py`, `static/index.html`), shared pipeline code (`demo.py`) |
| `scripts/` | data generation, validation, evaluation, retrieval, LoRA training, Kaggle runners |
| `data/kb_v1.json` | the 44-chunk knowledge base |
| `data/full/` | generated dataset (672 train / 168 locked test), quality report, test checksums |
| `data/sft/` | chat-format training data, validation split, folds, extractor/reply outputs |
| `data/rag/` | retrieval indexes, intent pools, retrieval evaluation results |
| `data/eval/` | baseline and final test results (metrics, predictions, per-record scores) |
| `data/adapters/` | trained LoRA adapters (extractor epoch 1, reply epoch 2) plus training logs |
| `docs/` | design notes: generation spec, evaluation method, chat format, RAG design, training write-ups |
| `kaggle_package/` | instructions for the Kaggle training runs |

## How it was built (short)

1. **Data:** scenario-based synthetic generator (56 scenarios x 3 languages x 3 phrasings), near-duplicate filtering, a validator with spec rules. Train uses two phrasings, the test set the third.
2. **Baseline:** zero-shot base model on the locked test set before any training.
3. **Retrieval:** dense multilingual MiniLM + FAISS; intent pools; compared against plain dense retrieval.
4. **Extractor:** LoRA (r=16, all linear layers), epoch picked on a validation split; out-of-fold predictions (4 grouped folds) were used to build realistic retrieval contexts for the reply data.
5. **Reply model:** LoRA on replies whose retrieved context contains every cited chunk; epoch picked on validation.
6. **Final test:** the whole pipeline once on the locked test set.

## Known limitations

- Synthetic, scenario-based data: test scores measure **new phrasings of known scenarios**, not new situations. Real customer language would be harder.
- Banglish handoff/clarification and some Bangla handoffs are unreliable; remaining failures are mostly invented numbers or timelines not in the context.
- The reply-training prompts contained gold "extracted fields", while the pipeline feeds the extractor's own predictions (a train/inference gap, disclosed in the docs).
- Each chat message is answered on its own; there is no conversation memory.
- Scoring is rule-based; no human evaluation was done.
- Roughly 142 MB of model weights are committed (two 70 MB safetensors files). If that is too heavy for you, move them to Git LFS or a release asset.

## License and credits

No license has been chosen yet: add a `LICENSE` file before publishing if you want others to reuse the code. The base model [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and the embedding model [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) are downloaded from Hugging Face under their own licenses; check their model cards. The LoRA adapters in this repo are derived from the Qwen model.
