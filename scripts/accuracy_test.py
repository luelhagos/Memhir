"""Compare three ways of grading the labelled images in test_images/:

  model alone    the model judges each line against the line above (model_verdict)
  model + SymPy  the same, with the SymPy second opinion folded in (verdict)
  global         one prompt grades the whole page against the final answer,
                 with no step conditioning (/check with mode=global)

Labels live in labels.json files, one per folder, next to the images:
    {"photo.jpg": [{"text": "3x = 25", "verdict": "error"}, ...]}
Label only lines whose right verdict is certain ("correct" or "error"), top to
bottom; anything else on the page is ignored. Images without labels are skipped.

Each image costs two model calls (step mode and global mode).

Usage (server must be running):
    python scripts/accuracy_test.py [base_url]     # default http://127.0.0.1:8000
"""

import base64
import json
import sys
import time
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

IMAGE_DIR = Path(__file__).resolve().parent.parent / "test_images"
MODES = [("model alone", "step", "model_verdict"), ("model + SymPy", "step", "verdict"), ("global", "global", "verdict")]
PAUSE_SECONDS = 2   # be gentle with the model's rate limit


def load_cases() -> list[tuple[Path, list[dict]]]:
    """Every labelled image that exists: (image path, its labelled lines)."""
    cases = []
    for label_file in sorted(IMAGE_DIR.rglob("labels.json")):
        for name, lines in json.loads(label_file.read_text()).items():
            if (label_file.parent / name).exists():
                cases.append((label_file.parent / name, lines))
    return cases


def check(base_url: str, path: Path, mode: str) -> dict:
    body = json.dumps({"image": base64.b64encode(path.read_bytes()).decode(), "mode": mode})
    request = urllib.request.Request(
        f"{base_url}/check", data=body.encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def check_with_retry(base_url: str, path: Path, mode: str) -> dict | None:
    for attempt in (1, 2):
        try:
            return check(base_url, path, mode)
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"  {mode} attempt {attempt} failed: {exc}")
            time.sleep(PAUSE_SECONDS * 3)
    return None


def squash(text: str) -> str:
    return "".join(text.split()).lower()


def similarity(label: dict, line: dict) -> float:
    return SequenceMatcher(None, squash(label["text"]), squash(line["text"])).ratio()


def match(labels: list[dict], lines: list[dict]) -> list[dict | None]:
    """For each labelled line, the line the model read that looks most like it (or None)."""
    unused = list(lines)
    matched = []
    for label in labels:
        best = max(unused, key=lambda line: similarity(label, line), default=None)
        if best is not None and similarity(label, best) >= 0.6:
            unused.remove(best)
            matched.append(best)
        else:
            matched.append(None)
    return matched


def as_label(verdict: str | None) -> str | None:
    """Labels know only correct / error: a 'consistent' line is a valid step."""
    return "correct" if verdict == "consistent" else verdict


def first_error(verdicts: list[str | None]) -> int | None:
    return next((i for i, v in enumerate(verdicts) if v == "error"), None)


def score(truth: list[str], said: list[str | None]) -> dict:
    """One image, one mode: the numbers that go into the table."""
    truth_first, said_first = first_error(truth), first_error(said)
    both = truth_first is not None and said_first is not None
    after = [i for i in range(len(truth)) if truth_first is not None and i > truth_first and truth[i] == "correct"]
    return {
        "images": 1,
        "exact": int(truth_first == said_first),
        "near": int(truth_first == said_first or (both and abs(truth_first - said_first) <= 1)),
        "false alarms": sum(1 for t, s in zip(truth, said) if t == "correct" and s == "error"),
        "unclear": sum(1 for s in said if s == "unclear"),
        "post-error valid": len(after),
        "post-error unflagged": sum(1 for i in after if said[i] != "error"),
    }


def add(total: dict, part: dict) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0) + value


def describe(truth: list[str], said: list[str | None]) -> str:
    tf, sf = first_error(truth), first_error(said)
    show = lambda i: "none" if i is None else f"line {i + 1}"
    return f"first error: truth {show(tf)}, said {show(sf)}"


def print_table(title: str, totals: dict[str, dict]) -> None:
    print(f"\n{title}")
    print(f"{'mode':<16}{'first error exact':>19}{'within 1 line':>15}{'false alarms':>14}{'unclear':>9}{'post-error valid unflagged':>28}")
    for name, t in totals.items():
        if not t:
            continue
        share = f"{t['post-error unflagged']}/{t['post-error valid']}" if t["post-error valid"] else "-"
        print(f"{name:<16}{t['exact']:>12}/{t['images']:<6}{t['near']:>8}/{t['images']:<6}{t['false alarms']:>14}{t['unclear']:>9}{share:>28}")


SYNTHETIC_FOLDERS = {"typed", "messy"}


def group_of(path: Path) -> str:
    """Generated sets live in the synthetic folders; everything else is a handwritten photo."""
    return "synthetic" if path.parent.name in SYNTHETIC_FOLDERS else "handwritten"


def main() -> int:
    base_url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    cases = load_cases()
    if not cases:
        print(f"No labelled images found under {IMAGE_DIR}")
        return 1
    totals = {group: {name: {} for name, _, _ in MODES} for group in ("handwritten", "synthetic", "all")}
    scored_lines = 0
    for path, labels in cases:
        truth = [label["verdict"] for label in labels]
        results = {mode: check_with_retry(base_url, path, mode) for mode in ("step", "global")}
        if any(r is None for r in results.values()):
            print(f"\n=== {path.name}: SKIPPED (no answer from the server)")
            continue
        print(f"\n=== {path.name}  ({len(labels)} labelled lines; step answered by {results['step'].get('model')}, "
              f"global by {results['global'].get('model')})")
        scored_lines += len(labels)
        for name, mode, field in MODES:
            said = [line and as_label(line[field]) for line in match(labels, results[mode]["lines"])]
            part = score(truth, said)
            add(totals[group_of(path)][name], part)
            add(totals["all"][name], part)
            print(f"  {name:<15} {describe(truth, said)}; false alarms {part['false alarms']}, unclear {part['unclear']}")
        time.sleep(PAUSE_SECONDS)
    for group, label in (("handwritten", "Handwritten photos"), ("synthetic", "Synthetic (typed and messy)"), ("all", "Combined")):
        if any(totals[group].values()):
            print_table(label, totals[group])
    scored = totals["all"][MODES[0][0]].get("images", 0)
    print(f"\n{scored} of {len(cases)} labelled images scored, {scored_lines} labelled lines. "
          "False alarms count every valid line called an error, including valid lines after the first mistake.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
