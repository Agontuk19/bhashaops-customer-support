"""BhashaOps local demo (Step 7): BazarBox customer-support assistant.

  .venv/bin/python app/demo.py                 # opens http://127.0.0.1:7860
  .venv/bin/python app/demo.py --selftest      # runs 3 messages through the pipeline without the web UI

Pipeline (the same code path that was evaluated on the locked test set):
  message -> extractor (base model + extractor LoRA) -> JSON
          -> retrieval (MiniLM + FAISS, intent pool + KB-41 rule; whole KB if the intent is unusable)
          -> reply model (same base model + reply LoRA), streamed.
One Qwen2.5-1.5B-Instruct base model is held in memory; the two adapters are switched on and off.
No gold labels exist here: every field comes from the models. Local only (127.0.0.1), nothing is uploaded.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # torch + faiss segfault on macOS with many threads

import argparse
import json
import re
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_lib as E
import rag_lib as R
import rag_pipeline as P
import validate_dataset as V

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
EXTRACTOR_ADAPTER = ROOT / "data/adapters/extractor_lora_v1/adapter_epoch1"
REPLY_ADAPTER = ROOT / "data/adapters/reply_lora_v1/adapter_epoch2"
MAX_NEW_EXTRACT, MAX_NEW_REPLY = 200, 768   # Bangla replies need many tokens (see docs/reply_training.md)

# invented examples (NOT taken from the dataset or the test set)
EXAMPLES = [
    ["আমার অর্ডার তিন দিন আগে দিয়েছি, এখনো আসেনি। কখন পাব?"],
    ["My bKash payment was deducted but the order shows failed. What should I do?"],
    ["ami product ta return korte chai, kivabe korbo?"],
    ["Can I cancel my order BB48213 now?"],
    ["Do you sell original iPhone 15 cases?"],
    ["amar refund ta kobe ashbe? card diye pay korechilam"],
]
_state = {}


def load():
    """Loads everything once: tokenizer, base model + 2 adapters, retrieval pipeline."""
    if _state:
        return _state
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    try:
        base = AutoModelForCausalLM.from_pretrained(BASE, dtype=dtype).to(device)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(EXTRACTOR_ADAPTER), adapter_name="extractor")
    model.load_adapter(str(REPLY_ADAPTER), adapter_name="reply")
    model.eval()
    pipe = P.RagPipeline(model=P.DEFAULT_MODEL, query_mode="both", k=44, use_intent_pool=True)
    valid = set(json.loads(P.POOLS_PATH.read_text(encoding="utf-8"))["pools"])
    _state.update(torch=torch, tok=tok, model=model, pipe=pipe, valid=valid, device=device, lock=threading.Lock())
    return _state


def _inputs(S, messages):
    text = S["tok"].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return S["tok"](text, return_tensors="pt").to(S["device"])


def extract(S, message):
    S["model"].set_adapter("extractor")
    enc = _inputs(S, E.extraction_messages(message))
    with S["torch"].no_grad():
        out = S["model"].generate(**enc, max_new_tokens=MAX_NEW_EXTRACT, do_sample=False, temperature=None, top_p=None, top_k=None,
                                  pad_token_id=S["tok"].pad_token_id)
    raw = S["tok"].decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return raw, E.parse_json_output(raw)


def retrieve(S, message, obj):
    intent = obj.get("intent") if isinstance(obj, dict) and obj.get("intent") in S["valid"] else None
    sq = obj.get("search_query") if isinstance(obj, dict) and isinstance(obj.get("search_query"), str) and obj["search_query"].strip() else None
    path = "intent pool" if intent else "whole knowledge base (fallback)"
    try:
        ids = S["pipe"].retrieve(message, sq, intent)
        if not ids:
            raise RuntimeError("empty")
    except Exception:
        ids, path = [c["id"] for c in S["pipe"].kb], "whole knowledge base (fallback)"
    return ids, path


def reply_messages(message, obj, ids, S):
    obj = obj if isinstance(obj, dict) else {}
    ents = obj.get("entities") if isinstance(obj.get("entities"), dict) else {}
    rsp = {"input": {"message": message, "language": obj.get("language"), "intent": obj.get("intent"),
                     "entities": {k: ents.get(k) for k in E.ENT_KEYS}, "context": R.build_context([(i, 0.0) for i in ids], S["pipe"].kb)}}
    return E.response_messages(rsp), rsp["input"]["context"]


def stream_reply(S, messages):
    from transformers import TextIteratorStreamer
    S["model"].set_adapter("reply")
    enc = _inputs(S, messages)
    streamer = TextIteratorStreamer(S["tok"], skip_prompt=True, skip_special_tokens=True)
    err = []

    def work():
        try:
            with S["torch"].no_grad():
                S["model"].generate(**enc, max_new_tokens=MAX_NEW_REPLY, do_sample=False, temperature=None, top_p=None, top_k=None,
                                    pad_token_id=S["tok"].pad_token_id, streamer=streamer)
        except Exception as e:  # make the consumer stop instead of hanging
            err.append(e)
            streamer.end_of_stream = True
            streamer.text_queue.put(streamer.stop_signal)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    text = ""
    for piece in streamer:
        text += piece
        yield text
    t.join()
    if err:
        raise err[0]


def grounding_check(reply, message, context_chunks):
    """Cheap rule check: numbers in the reply that appear in neither the message nor the retrieved context."""
    allowed = set(V.ints_in(message))
    for c in context_chunks:
        allowed |= set(V.ints_in(c["text"]))
    extra = sorted(set(V.ints_in(reply)) - allowed)
    return extra


def warnings_for(raw, obj, path, valid):
    w = []
    if obj is None:
        w.append("The extractor did not return valid JSON.")
    elif not E.schema_ok(obj):
        w.append("The extractor output does not match the expected schema.")
    if not (isinstance(obj, dict) and obj.get("intent") in valid):
        w.append("The intent is not one of the 8 known intents, so the whole knowledge base was used.")
    return w


def run(message):
    """Generator for the UI: yields (extracted_md, retrieved_md, reply_text, status_md)."""
    message = (message or "").strip()
    if not message:
        yield "", "", "", "Type a message first."
        return
    S = load()
    with S["lock"]:
        yield "_extracting..._", "", "", "Step 1/3: extracting fields"
        raw, obj = extract(S, message)
        shown = json.dumps(obj, ensure_ascii=False, indent=2) if obj is not None else raw
        ext_md = f"```json\n{shown}\n```"
        yield ext_md, "_retrieving..._", "", "Step 2/3: retrieving knowledge"
        ids, path = retrieve(S, message, obj)
        kb = {c["id"]: c for c in S["pipe"].kb}
        if path.startswith("intent"):
            ret_md = f"Path: **{path}** - {len(ids)} chunks\n\n" + "\n".join(f"- `{i}` {kb[i]['title']}" for i in ids)
        else:
            ret_md = f"Path: **{path}** - all {len(ids)} chunks are given to the reply model."
        msgs, _ = reply_messages(message, obj, ids, S)
        yield ext_md, ret_md, "", "Step 3/3: writing the reply"
        text = ""
        for text in stream_reply(S, msgs):
            yield ext_md, ret_md, text, "Step 3/3: writing the reply"
        warn = warnings_for(raw, obj, path, S["valid"])
        extra = grounding_check(text, message, [kb[i] for i in ids])
        if extra:
            warn.append(f"Grounding check: the reply contains number(s) {extra} that are not in the message or the retrieved context.")
        status = "Done. " + (" ".join(f"Warning: {x}" for x in warn) if warn else "No automatic warnings (rule checks only; not proof the answer is correct).")
        yield ext_md, ret_md, text, status


CSS = """
.gradio-container {max-width: 820px !important; margin: 0 auto !important; font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Noto Sans Bengali', 'Kohinoor Bangla', 'Segoe UI', sans-serif !important;}
footer {display: none !important;}
#header {text-align: center; padding: 18px 0 4px;}
#header h1 {font-size: 1.7rem; font-weight: 700; margin: 0; letter-spacing: -0.01em;}
#header p {color: var(--body-text-color-subdued); margin: 6px 0 0; font-size: 0.98rem;}
.message {font-size: 1rem !important; line-height: 1.6 !important;}
.bubble-wrap {padding-top: 8px;}
"""


def chat_fn(message, history):
    """One customer message in, the reply streamed out. (Each message is answered on its own; there is no conversation memory.)"""
    text = ""
    for _ext, _ret, text, _status in run(message):
        yield text if text else "Thinking..."


def build_ui():
    import gradio as gr
    with gr.Blocks(title="BazarBox Support", fill_height=True) as ui:
        gr.HTML('<div id="header"><h1>BazarBox Support</h1>'
                '<p>Ask about orders, delivery, refunds, returns and payments - in Bangla, English or Banglish.</p></div>')
        gr.ChatInterface(
            chat_fn,
            chatbot=gr.Chatbot(height=520, placeholder="<div style='opacity:.6'>How can we help you today?</div>",
                               layout="bubble", show_label=False, autoscroll=True),
            textbox=gr.Textbox(placeholder="Type your message...", container=False, scale=7, autofocus=True),
            examples=[x[0] for x in EXAMPLES],
            submit_btn=True, stop_btn=False, fill_height=True, concurrency_limit=1,
        )
    return ui


def selftest():
    for m in [EXAMPLES[1][0], EXAMPLES[2][0], EXAMPLES[0][0]]:
        last = None
        for last in run(m):
            pass
        print("\nMESSAGE:", m, "\nEXTRACTED:", last[0].replace("\n", " ")[:300], "\nRETRIEVED:", last[1].split("\n")[0],
              "\nREPLY:", last[2][:400], "\nSTATUS:", last[3], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        load()   # load before opening the page so the first message is not also the loading step
        import gradio as gr
        build_ui().launch(server_name="127.0.0.1", server_port=a.port, inbrowser=False,
                          theme=gr.themes.Soft(primary_hue="orange", neutral_hue="slate", radius_size="lg"), css=CSS)
