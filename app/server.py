"""BhashaOps chat server: a small FastAPI app that serves the JS front end (app/static) and streams replies.

  .venv/bin/python app/server.py            # http://127.0.0.1:8000
  .venv/bin/python app/server.py --port 8080

Model code is shared with the pipeline in app/demo.py (same base model + two LoRA adapters, same retrieval).
Local only (127.0.0.1). One message is processed at a time.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo  # noqa: E402  (sets OMP_NUM_THREADS before torch is imported)

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

app = FastAPI(title="BazarBox Support")


class Chat(BaseModel):
    message: str


@app.get("/")
def index():
    return FileResponse(HERE / "static/index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/examples")
def examples():
    return [x[0] for x in demo.EXAMPLES]


@app.post("/api/chat")
def chat(body: Chat):
    """Streams the reply as plain text (UTF-8 chunks)."""
    message = body.message.strip()[:1000]

    def gen():
        sent = ""
        try:
            for _e, _r, text, _s in demo.run(message):
                if text and len(text) > len(sent):
                    yield text[len(sent):]
                    sent = text
        except Exception as exc:  # never leave the page hanging
            print("chat error:", repr(exc), flush=True)
            if not sent:
                yield "\u0000ERROR"
    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    demo.load()   # load models before opening the page
    print(f"\nReady: http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
