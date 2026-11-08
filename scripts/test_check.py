"""Send every image in test_images/ to /check and print lines + verdicts.

Usage (server must be running):
    python scripts/test_check.py [base_url]     # default http://127.0.0.1:8000
"""

import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

IMAGE_DIR = Path(__file__).resolve().parent.parent / "test_images"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MARKS = {"correct": "OK ", "error": "ERR", "unclear": " ? "}


def post_image(base_url: str, path: Path) -> dict:
    body = json.dumps({"image": base64.b64encode(path.read_bytes()).decode()})
    request = urllib.request.Request(
        f"{base_url}/check",
        data=body.encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def print_result(result: dict) -> None:
    for line in result["lines"]:
        print(f"  [{MARKS[line['verdict']]}] {line['index']}: {line['text']}")
        print(f"        reason: {line['reason']}")
        if line["hint"]:
            print(f"        hint:   {line['hint']}")
        print(f"        bbox:   {line['bbox']}")
    print(f"  summary: {result['summary']}")


def main() -> int:
    base_url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    images = sorted(p for p in IMAGE_DIR.glob("*") if p.suffix.lower() in EXTENSIONS)
    if not images:
        print(f"No images found in {IMAGE_DIR}")
        return 1
    failures = 0
    for path in images:
        print(f"\n=== {path.name} ===")
        try:
            print_result(post_image(base_url, path))
        except urllib.error.HTTPError as exc:
            failures += 1
            print(f"  HTTP {exc.code}: {exc.read().decode()}")
        except TimeoutError:
            failures += 1
            print("  Timed out waiting for the server.")
        except urllib.error.URLError as exc:
            print(f"  Cannot reach {base_url} ({exc.reason}). Is uvicorn running?")
            return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
