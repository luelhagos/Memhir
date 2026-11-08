"""Does Tinker's OpenAI-style endpoint read a handwritten line crop with the fine-tuned sampler?

    export TINKER_API_KEY=...
    python scripts/test_tinker_reader.py tinker://850d4193-fe55-5ed1-8486-a136d7d5b94c:train:0/sampler_weights/002100

Reads the held-out crops in training/data/test.jsonl that came from our own photos
(or the first few HME100K lines) and prints truth against reading. If this works,
the deployed app can use the open reader with TINKER_API_KEY + TINKER_MODEL and no sidecar.
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TINKER_MODEL", sys.argv[1] if len(sys.argv) > 1 else "")
import main  # noqa: E402

if not main.TINKER_API_KEY or not main.TINKER_MODEL:
    sys.exit("need TINKER_API_KEY in the environment and the sampler path as the argument")
rows = [json.loads(l) for l in (ROOT / "training" / "data" / "test.jsonl").read_text().splitlines()]
rows = [r for r in rows if r["source"] == "ours"][:5] or rows[:5]
crops = [(ROOT / "training" / r["image"]).read_bytes() for r in rows]
t = time.perf_counter()
import urllib.error
try:
    texts = main.read_with_tinker(crops)
except urllib.error.HTTPError as exc:
    body = exc.read().decode(errors="ignore")[:600]
    sys.exit(f"endpoint refused: HTTP {exc.code} at {main.TINKER_BASE_URL}\n{body}")
except Exception as exc:
    sys.exit(f"endpoint refused: {exc}")
print(f"{len(texts)} lines in {round(time.perf_counter() - t, 1)} s")
right = 0
for r, g in zip(rows, texts):
    ok = main.squash_text(r["text"]) == main.squash_text(g or "")
    right += ok
    print(f"  {'ok  ' if ok else 'miss'} truth: {r['text']:<28} read: {g!r}")
print(f"{right}/{len(rows)} exact")
