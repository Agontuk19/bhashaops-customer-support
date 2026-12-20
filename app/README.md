# BhashaOps local demo

```bash
.venv/bin/python app/server.py            # chat page (HTML/CSS/JS), then open http://127.0.0.1:8000
.venv/bin/python app/demo.py --selftest   # 3 messages through the pipeline, no web page
.venv/bin/python app/demo.py              # older Gradio version of the page (port 7860), kept for reference
```
Files: `app/server.py` (FastAPI; streams replies), `app/static/index.html` (the whole front end, plain JS, no build step), `app/demo.py` (model + retrieval pipeline code shared by both).

What it does: message -> extractor (Qwen2.5-1.5B-Instruct + extractor LoRA, epoch 1) -> JSON -> retrieval (MiniLM + FAISS, intent pool,
KB-41 rule, whole-KB fallback) -> reply model (same base + reply LoRA, epoch 2), streamed. The page is a plain chat window (each message is answered on its own; no conversation memory). Extraction and retrieval run behind the scenes.
Same code path as the locked-test pipeline (`scripts/run_pipeline_test.py`); no gold labels exist at run time.

Notes
- Start-up takes about 40 s (loads the model); a message takes roughly 10-30 s (longer in Bangla). Close heavy apps first: this is an 8 GB machine.
- It binds to 127.0.0.1 only; nothing is uploaded. No deployment config is included (you said you would deploy manually).
- Needs: adapters in `data/adapters/extractor_lora_v1/adapter_epoch1` and `data/adapters/reply_lora_v1/adapter_epoch2`, the FAISS index in `data/rag/indexes/`, the KB.
- Known limits: Banglish is the weakest language; synthetic data and a fictional company; replies not human-reviewed.
- For deployment later: the app needs the base model weights (~3 GB), the two adapters (~70 MB each), `data/kb_v1.json`, `data/rag/`, and `scripts/*.py` it imports.
