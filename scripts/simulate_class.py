"""Bring the teacher view to life with one phone: post labelled test pages as
other desks, so /teacher shows a class (desks 2..N) while the real phone is desk 1.

    python scripts/simulate_class.py                 # desks 2-7, one check each, 3 s apart
    python scripts/simulate_class.py --desks 4 --server http://127.0.0.1:8000 --pause 1
    python scripts/simulate_class.py --fix 3          # then desk 3 posts a correct page: its error resolves

Each check is a real /check (one Gemini call per page; the result cache answers
if the model is down). No photos are kept server-side beyond the laptop screen's
last frame per desk.
"""

import argparse
import base64
import json
import random
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "test_images" / "typed" / f"typed_{i:02d}.png" for i in range(1, 13)]
PAGES += [ROOT / "test_images" / "New_test_images" / f"{i}.jpeg" for i in range(1, 5)]
PAGES += [ROOT / "test_images" / "test2_f.jpeg"]
PAGES = [p for p in PAGES if p.exists()]


def check(server: str, image: Path, desk: str) -> dict:
    body = json.dumps({"image": base64.b64encode(image.read_bytes()).decode(), "desk": desk}).encode()
    req = urllib.request.Request(f"{server}/check", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--desks", type=int, default=6, help="how many simulated desks (numbered from 2)")
    ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--fix", default=None, help="desk number that then posts a page with no mistake")
    args = ap.parse_args()
    random.seed(args.seed)
    assert PAGES, "no test pages found"
    pages = random.sample(PAGES, min(args.desks, len(PAGES))) if not args.fix else []
    for i, page in enumerate(pages):
        desk = str(i + 2)
        try:
            r = check(args.server, page, desk)
            errors = [l for l in r["lines"] if l["verdict"] == "error"]
            print(f"desk {desk}: {page.name:<16} {len(r['lines'])} lines, {len(errors)} error(s), {r.get('server_ms')} ms, model {r.get('model')}")
        except Exception as exc:
            print(f"desk {desk}: {page.name} failed ({exc})")
        time.sleep(args.pause)
    if args.fix:
        good = ROOT / "test_images" / "typed" / "typed_01.png"
        r = check(args.server, good, args.fix)
        print(f"desk {args.fix}: posted a clean page -> verdicts {[l['verdict'] for l in r['lines']]}")


if __name__ == "__main__":
    main()
