"""Serve the fine-tuned handwriting reader to the Memhir app.

A tiny HTTP sidecar: the app (main.py) POSTs line crops here and gets the text
back. Runs in training/.venv (Tinker SDK, torch); the app's own venv stays light.

    cd training && source .venv/bin/activate
    python serve_reader.py --model-path tinker://99e96671-ed98-565e-8488-4d2552d03191:train:0/sampler_weights/final
    # then, in the app's .env:  MEMHIR_READER_URL=http://127.0.0.1:8001

POST /read   {"image": "<base64 jpeg>"}                 -> {"text": "...", "ms": 812}
POST /read   {"images": ["<b64>", "<b64>", ...]}       -> {"texts": [...], "ms": 1430}   (read concurrently)
GET  /health                                          -> {"model_path": "...", "reads": 12}
"""

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval import PROMPT, renderer_name  # noqa: E402

loop = asyncio.new_event_loop()
state = {"read": None, "model_path": "", "reads": 0}


async def make_reader(model_path: str | None, base_model: str, image_side: int = 640):
    """A read(jpeg) -> text coroutine backed by a Tinker sampling client, prompting exactly as training did."""
    import tinker
    from tinker import types
    from PIL import Image, ImageOps
    from tinker_cookbook.image_processing_utils import get_image_processor, resize_image
    from tinker_cookbook.renderers import ImagePart, Message, TextPart, get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    renderer = get_renderer(name=renderer_name(base_model), tokenizer=get_tokenizer(base_model), image_processor=get_image_processor(base_model))
    service = tinker.ServiceClient()
    sampling = await (service.create_sampling_client(model_path=model_path) if model_path else service.create_sampling_client(base_model=base_model))
    params = types.SamplingParams(max_tokens=64, temperature=0.0, stop=renderer.get_stop_sequences())

    async def read(jpeg: bytes) -> str:
        pil = resize_image(ImageOps.exif_transpose(Image.open(io.BytesIO(jpeg))).convert("RGB"), max_size=image_side)
        prompt = renderer.build_generation_prompt([Message(role="user", content=[ImagePart(type="image", image=pil), TextPart(type="text", text=PROMPT)])])
        result = await sampling.sample(prompt=prompt, num_samples=1, sampling_params=params)
        message, _ = renderer.parse_response(result.sequences[0].tokens)
        text = get_text_content(message).strip()
        return text.splitlines()[0] if text else ""
    return read


def b64_bytes(text: str) -> bytes:
    return base64.b64decode(text.split(",", 1)[-1])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):   # one line per request, no noise
        sys.stderr.write("reader: " + (fmt % args) + "\n")

    def send_json(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.send_json(200, {"model_path": state["model_path"], "reads": state["reads"]})
        self.send_json(404, {"detail": "GET /health or POST /read"})

    def do_POST(self):
        if self.path != "/read":
            return self.send_json(404, {"detail": "POST /read"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            images = body.get("images") or ([body["image"]] if body.get("image") else [])
            if not images:
                return self.send_json(400, {"detail": "image or images missing"})
            started = time.perf_counter()
            async def read_all(blobs):   # built on the loop's own thread: gather needs a running loop
                return await asyncio.gather(*(state["read"](b) for b in blobs))
            texts = asyncio.run_coroutine_threadsafe(read_all([b64_bytes(img) for img in images]), loop).result(timeout=60)
            state["reads"] += len(texts)
            ms = round((time.perf_counter() - started) * 1000)
            self.send_json(200, {"text": texts[0], "ms": ms} if "image" in body and "images" not in body else {"texts": texts, "ms": ms})
        except Exception as exc:
            self.send_json(500, {"detail": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MEMHIR_READER_PATH", ""), help="tinker://.../sampler_weights/final; omit for the base model")
    ap.add_argument("--base-model", default=os.environ.get("MEMHIR_READER_BASE", "Qwen/Qwen3.5-4B"))
    ap.add_argument("--image-side", type=int, default=int(os.environ.get("MEMHIR_READER_IMAGE_SIDE", "640")), help="the crop size the adapter was trained with")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8001")))
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="0.0.0.0 inside a container")
    args = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(HERE / ".env")
    load_dotenv(HERE.parent / ".env")
    import threading
    threading.Thread(target=loop.run_forever, daemon=True).start()
    model_path = args.model_path or None
    state["read"] = asyncio.run_coroutine_threadsafe(make_reader(model_path, args.base_model, args.image_side), loop).result(timeout=120)
    state["model_path"] = model_path or f"base:{args.base_model}"
    print(f"reader ready: {state['model_path']} on http://{args.host}:{args.port}  (set MEMHIR_READER_URL=http://127.0.0.1:{args.port} in the app's .env)", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
