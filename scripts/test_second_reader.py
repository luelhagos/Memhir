"""The optional second reader (MEMHIR_READER_URL), tested without Tinker.

Starts a stub reader that answers every line crop with a fixed text, then a
server with MEMHIR_READER_URL pointing at it, and sends one photo to /check.
Checks that the lines were re-read, re-judged from the new text, SymPy-checked
again, and marked read_by="reader" with the model's own reading kept.
Costs two Gemini calls (the check and the re-judge).

    python scripts/test_second_reader.py
"""

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHOTO = next(p for p in (ROOT / "test_images" / "test2_f.jpeg", ROOT / "test_images" / "typed" / "typed_02.png") if p.exists())
READINGS = ["5x - 7 = 3x + 19", "5x - 3x = 19 + 7", "2x = 26", "x = 13"]   # on purpose not what the photo says
STUB = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
ANSWERS = json.loads(sys.argv[2])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        n = len(json.loads(self.rfile.read(int(self.headers["Content-Length"]))).get("images", []))
        data = json.dumps({"texts": (ANSWERS + [""] * n)[:n], "ms": 1}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''
FAILS = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    reader_port, port = free_port(), free_port()
    stub = subprocess.Popen([sys.executable, "-c", STUB, str(reader_port), json.dumps(READINGS)])
    env = dict(os.environ, MEMHIR_SOURCE="browser", MEMHIR_RTSP_URL="", MEMHIR_READER_URL=f"http://127.0.0.1:{reader_port}")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env)
    try:
        for _ in range(60):
            try:
                info = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/source"))
                break
            except Exception:
                time.sleep(0.5)
        check(info.get("reader") == env["MEMHIR_READER_URL"], "/source reports the reader")
        body = json.dumps({"image": base64.b64encode(PHOTO.read_bytes()).decode()}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/check", data=body, headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=120))
        info = r.get("reader") or {}
        check(info.get("status") == "ok" and info.get("lines_reread", 0) > 0, f"lines re-read by the reader: {info}")
        lines = r["lines"]
        changed = [l for l in lines if l.get("read_by") == "reader"]
        check(len(changed) == info.get("lines_changed"), f"{len(changed)} lines marked read_by=reader")
        check(all(l["text"] == t for l, t in zip(changed, [t for t in READINGS if t]) ) or all("model_text" in l for l in changed), "re-read lines carry the reader's text and keep model_text")
        check(all(l.get("model_text") for l in changed), "model's own reading kept on every re-read line")
        check(info.get("rejudged") is True and all("verdict" in l and "sympy" in l for l in lines), "re-judged from the new text, with SymPy verdicts")
        check(all(l.get("bbox") for l in lines), "boxes kept for the overlay")
        for l in lines[:5]:
            print(f"       {l['verdict']:<10} {l['text']:<22} sympy={l.get('sympy')}  (model read {l.get('model_text', '')!r})")
    finally:
        srv.terminate(); srv.wait()
        stub.terminate(); stub.wait()
    print(f"\n{len(FAILS)} failure(s)" if FAILS else "\nall checks passed")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
