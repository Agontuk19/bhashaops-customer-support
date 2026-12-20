<div align="center">

# BhashaOps

**A Bangla, English and Banglish customer-support assistant built on open-weight models.**

Structured extraction, knowledge-base retrieval and grounded replies in one pipeline, powered by a 1.5B-parameter model with two LoRA adapters.

![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/base_model-Qwen2.5--1.5B--Instruct-f26a1b)
![Fine-tuning](https://img.shields.io/badge/fine--tuning-LoRA%20%2F%20PEFT-blueviolet)
![Retrieval](https://img.shields.io/badge/retrieval-FAISS-0a7)

<img src="docs/assets/ui-welcome.jpg" alt="BhashaOps chat interface" width="760">

</div>

## Overview

BhashaOps answers customer messages for **BazarBox**, a fictional Bangladeshi e-commerce platform. Customers write in Bangla script, English, or Banglish (romanised Bangla). The system understands the request, finds the relevant policy text, and writes a reply in the customer's own language and style.

## Features

- **Three languages, one model.** Bangla, English and Banglish handled by the same pipeline.
- **Structured extraction.** Every message is turned into JSON: language, intent, entities (order ID, product, payment method, amount) and a search query.
- **Retrieval-grounded replies.** Answers use only retrieved knowledge-base text, with intent-aware retrieval and a whole-KB fallback.
- **Four reply behaviours.** Answer, answer with handoff to human support, ask a clarifying question, or abstain.
- **Two small adapters, one base model.** Both tasks share a single Qwen2.5-1.5B-Instruct and switch LoRA adapters at run time.
- **Reproducible evaluation.** A locked test set with checksums and a rule-based scorer.

## Architecture

```mermaid
flowchart LR
    A[Customer message] --> B["Extractor<br/>Qwen2.5-1.5B + LoRA"]
    B -->|"language, intent,<br/>entities, query"| C["Retriever<br/>MiniLM + FAISS"]
    K[(Knowledge base<br/>44 chunks)] --> C
    C -->|top chunks| D["Reply model<br/>Qwen2.5-1.5B + LoRA"]
    B --> D
    D --> E[Reply]
```

| Component | Detail |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Fine-tuning | LoRA (r=16, alpha=32) on all attention and MLP projections, trained on a free Kaggle T4 |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` with a FAISS flat inner-product index |
| Retrieval | Per-intent chunk pools ranked by similarity, plus a rule for working-day policy text |
| Serving | FastAPI with streamed responses and a plain HTML/CSS/JS front end |

## Performance

Evaluated on a locked, held-out test set of 168 messages (56 per language) with a rule-based scorer that checks language, unsupported numbers and timelines, guarantees, and handoff, clarify and abstain behaviour.

**Extraction**

| Metric | Base model (zero-shot) | BhashaOps |
|---|---|---|
| Schema valid | 0.345 | **0.994** |
| Language accuracy | 0.524 | **0.994** |
| Intent accuracy | 0.679 | **0.887** |
| Entities exact match | 0.589 | **0.941** |
| Full exact match | 0.262 | **0.857** |

**End-to-end pipeline** (extractor, then retrieval, then reply)

| Metric | Base model (given gold context) | BhashaOps |
|---|---|---|
| Clean replies | 0.494 | **0.810** |
| Correct behaviour | 0.536 | **0.827** |
| Strict pass | 0.292 | **0.708** (95% CI 0.64 to 0.77) |

Strict pass by language: English 0.857, Bangla 0.679, Banglish 0.589.

## Getting started

**Requirements:** Python 3.13 and about 6 GB of free memory. Apple Silicon, CUDA and CPU are detected automatically.

```bash
git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python app/server.py
```

Wait for `Ready: http://127.0.0.1:8000`, then open that address. The base model (about 3 GB) downloads from Hugging Face on first start; the trained adapters ship with the repository.

### API

The chat page talks to a single streaming endpoint:

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "ami kivabe order return korte pari?"}'
```

The reply streams back as plain UTF-8 text.

## Project structure

```
.
├── app/                 Chat server (FastAPI) and front end (static/index.html)
├── scripts/             Data generation, validation, evaluation, retrieval, training
├── data/
│   ├── kb_v1.json       Knowledge base (44 chunks)
│   ├── full/            Generated dataset: 672 train, 168 locked test, checksums
│   ├── sft/             Chat-format training data, validation split, folds
│   ├── rag/             Retrieval indexes, intent pools, retrieval results
│   ├── eval/            Baseline and final test results
│   └── adapters/        Trained LoRA adapters and training logs
├── docs/                Design notes and training write-ups
└── kaggle_package/      Instructions for the Kaggle training runs
```

## Training and evaluation

The dataset is generated from 56 scenarios in three languages and three phrasings each, filtered for near-duplicates and checked by a spec validator. Training uses two phrasings per scenario, and the test set uses the third.

| Stage | Script | Notes |
|---|---|---|
| Validate data | `scripts/validate_dataset.py`, `scripts/validate_rag_chat_data.py` | Spec and consistency checks |
| Baseline and test evaluation | `scripts/run_eval.py`, `scripts/run_pipeline_test.py` | Reads the locked test set only |
| Train extractor | `scripts/train_lora.py`, `scripts/kaggle_run_extractor.py` | Epoch chosen on a validation split; 4-fold out-of-fold predictions |
| Build reply data | `scripts/build_rag_reply_data.py` | Contexts retrieved from the extractor's own predictions |
| Train reply model | `scripts/train_lora.py`, `scripts/kaggle_run_reply.py` | Epoch chosen on validation |

Quick checks that need no model:

```bash
python3 scripts/test_eval.py
cd data/full && shasum -a 256 -c test_checksums.sha256
```

Each design step is written up in [`docs/`](docs): [generation spec](docs/generation_spec_v2.md), [evaluation methodology](docs/evaluation_methodology.md), [RAG design](docs/rag_design.md), [extractor training](docs/extractor_training.md) and [reply training](docs/reply_training.md).

## Tech stack

PyTorch, Hugging Face Transformers and PEFT, Sentence-Transformers, FAISS, FastAPI.

## Acknowledgements

Built on [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
