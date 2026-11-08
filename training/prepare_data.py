"""Build train/test JSONL for the handwriting reader.

Sources:
  1. HME100K (unpacked under data/HME100K/): a random subset, LaTeX targets
     converted to plain keyboard text; lines that keep a backslash are dropped.
  2. Our own labelled photos (../test_images/**/labels.json): each photo is
     sent once to the running Memhir server, every labelled line is cropped by
     the bounding box the model returned, and the crop is paired with the
     LABEL text (the truth), not with the model's reading.

Output lines: {"image": "<path relative to this folder>", "text": "<target>", "source": "hme100k" | "ours"}

Usage:
    python prepare_data.py --hf SoyVitou/Latex-Math-HME100K --train-n 5000 --test-n 500   # Hugging Face copy (2.3 GB)
    python prepare_data.py --hme data/HME100K --train-n 5000 --test-n 500                # the official download
    python prepare_data.py --no-hme            # only our own crops
"""

import argparse
import base64
import json
import random
import re
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CROPS = DATA / "crops"
TEST_IMAGES = HERE.parent / "test_images"
SYNTHETIC_FOLDERS = {"typed", "messy"}   # generated sets: not handwriting, not used here

LATEX_SWAPS = [
    (re.compile(r"\^\s*\{([^{}]*)\}"), r"^\1"),
    (re.compile(r"_\s*\{([^{}]*)\}"), r"_\1"),
    (re.compile(r"\\frac\s*\{\s*([0-9a-zA-Z]+)\s*\}\s*\{\s*([0-9a-zA-Z]+)\s*\}"), r"\1/\2"),   # simple fraction: 1/2
    (re.compile(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}"), r"(\1)/(\2)"),
    (re.compile(r"\\sqrt\s*\{([^{}]*)\}"), r"sqrt(\1)"),
    (re.compile(r"\\(times|cdot)"), "*"),
    (re.compile(r"\\(div)"), "/"),
    (re.compile(r"\\(pi|alpha|beta|theta|lambda)"), r"\1"),
    (re.compile(r"\\(left|right)"), ""),
    (re.compile(r"\\(le|leq)"), "<="),
    (re.compile(r"\\(ge|geq)"), ">="),
    (re.compile(r"\\(ne|neq)"), "!="),
    (re.compile(r"\\pm"), "+-"),
    (re.compile(r"[{}]"), ""),
]


def latex_to_plain(latex: str) -> str | None:
    """LaTeX -> the plain keyboard text the app uses; None if something is left we cannot express."""
    text = latex.strip()
    for _ in range(4):   # nested forms (\frac{x^{2}}{3}) resolve from the inside out over a few passes
        before = text
        for pattern, replacement in LATEX_SWAPS:
            text = pattern.sub(replacement, text)
        if text == before:
            break
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+", " ", text).strip()
    return None if "\\" in text or not text else text


CHEMISTRY = re.compile(r"[A-Z][a-z]?\s*_|\b(NaOH|HCl|H\s*_\s*\{?\s*2|CuSO|CO\s*_)")   # element-style labels: not math


def tidy(plain: str) -> str:
    """Space-tokenised LaTeX ('3 x + 2') -> the app's spacing ('3x + 2', 'x^2', '(x - 1)(x + 2)')."""
    plain = re.sub(r"(?<=[0-9a-zA-Z)])\s+(?=[0-9a-zA-Z(])", "", plain)   # join tokens inside a term
    plain = re.sub(r"\s*([=+\-*/<>!])\s*", r" \1 ", plain)             # one space around these operators
    plain = re.sub(r"\s*\^\s*", "^", plain)                            # none around ^
    plain = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", plain)                 # 1/2, not 1 / 2
    plain = re.sub(r"\(\s+", "(", plain)
    plain = re.sub(r"\s+\)", ")", plain)
    return re.sub(r"\s+", " ", plain).strip()


def load_hf(name: str, train_n: int, test_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """The Hugging Face copy of HME100K: columns id, image, text (space-tokenised LaTeX)."""
    import datasets
    out_dir = DATA / "hme_images"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = datasets.load_dataset(name, split="train").shuffle(seed=seed)
    rows, wanted = [], train_n + test_n
    for example in ds:
        if len(rows) >= wanted:
            break
        latex = example["text"]
        if CHEMISTRY.search(latex):
            continue
        plain = latex_to_plain(latex)
        if not plain:
            continue
        path = out_dir / f"{example['id']}.jpg"
        if not path.exists():
            example["image"].convert("RGB").save(path, quality=90)
        rows.append({"image": str(path.relative_to(HERE)), "text": tidy(plain), "source": "hme100k"})
    print(f"{name}: kept {len(rows)} of the first rows scanned (chemistry and unconvertible LaTeX dropped)")
    return rows[:train_n], rows[train_n:train_n + test_n]


def load_hme(root: Path, split: str) -> list[dict]:
    """HME100K label files are 'name<TAB>latex' per line, under HME100K/<split>/ (or directly under the root)."""
    if (root / split / f"{split}_labels.txt").exists():
        root = root / split
    labels = root / f"{split}_labels.txt"
    if not labels.exists():
        print(f"  no {labels.name} under {root}; skipping HME100K {split}")
        return []
    rows = []
    for line in labels.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "\t" not in line:
            continue
        name, latex = line.split("\t", 1)
        plain = latex_to_plain(latex)
        image = root / f"{split}_images" / name
        if plain and image.exists():
            rows.append({"image": str(image.relative_to(HERE)), "text": plain, "source": "hme100k"})
    return rows


def labelled_photos() -> list[tuple[Path, list[dict]]]:
    cases = []
    for label_file in sorted(TEST_IMAGES.rglob("labels.json")):
        if label_file.parent.name in SYNTHETIC_FOLDERS:
            continue
        for name, lines in json.loads(label_file.read_text()).items():
            path = label_file.parent / name
            if path.exists():
                cases.append((path, lines))
    return cases


def check(server: str, path: Path) -> dict:
    body = json.dumps({"image": base64.b64encode(path.read_bytes()).decode()})
    request = urllib.request.Request(f"{server}/check", data=body.encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


SUPERSCRIPTS = str.maketrans({"²": "^2", "³": "^3", "⁴": "^4", "×": "*", "−": "-", "·": "*"})


def squash(text: str) -> str:
    """Compare the way the app does: no spaces, lower case, ² and ^2 the same."""
    return "".join(text.translate(SUPERSCRIPTS).split()).lower()


def best_match(label: dict, lines: list[dict]) -> dict | None:
    scored = [(SequenceMatcher(None, squash(label["text"]), squash(line["text"])).ratio(), line) for line in lines]
    ratio, line = max(scored, key=lambda pair: pair[0], default=(0, None))
    return line if ratio >= 0.6 else None


def crop_line(photo: Path, bbox: list[int], out: Path) -> None:
    """bbox is [ymin, xmin, ymax, xmax] on a 0-1000 scale of the upright image."""
    img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    w, h = img.size
    ymin, xmin, ymax, xmax = bbox
    pad_x, pad_y = int(0.03 * w), int(0.02 * h)
    box = (max(0, xmin * w // 1000 - pad_x), max(0, ymin * h // 1000 - pad_y),
           min(w, xmax * w // 1000 + pad_x), min(h, ymax * h // 1000 + pad_y))
    img.crop(box).save(out, quality=92)


def our_crops(server: str) -> list[dict]:
    """One /check per labelled photo; each labelled line becomes a crop with the label as target."""
    CROPS.mkdir(parents=True, exist_ok=True)
    rows = []
    for photo, labels in labelled_photos():
        try:
            result = check(server, photo)
        except Exception as exc:
            print(f"  {photo.name}: no answer from the server ({exc}); skipped")
            continue
        used = []
        for i, label in enumerate(labels):
            line = best_match(label, [l for l in result["lines"] if l not in used])
            if line is None or line["bbox"] == [0, 0, 0, 0]:
                print(f"  {photo.name}: label {i + 1} ({label['text']}) not matched to a read line; skipped")
                continue
            used.append(line)
            out = CROPS / f"{photo.parent.name}_{photo.stem}_{i + 1}.jpg"
            crop_line(photo, line["bbox"], out)
            rows.append({"image": str(out.relative_to(HERE)), "text": label["text"], "source": "ours"})
    return rows


def write(rows: list[dict], path: Path) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    from collections import Counter
    counts = ", ".join(f"{n} {src}" for src, n in sorted(Counter(r["source"] for r in rows).items()))
    print(f"  {path.relative_to(HERE)}: {len(rows)} lines ({counts})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hme", default="data/HME100K")
    ap.add_argument("--hf", default=None, help="Hugging Face dataset name instead of a local HME100K copy")
    ap.add_argument("--no-hme", action="store_true")
    ap.add_argument("--train-n", type=int, default=5000)
    ap.add_argument("--test-n", type=int, default=500)
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)
    DATA.mkdir(exist_ok=True)

    train, test = [], []
    if args.hf:
        train, test = load_hf(args.hf, args.train_n, args.test_n, args.seed)
    elif not args.no_hme:
        root = HERE / args.hme
        hme_train, hme_test = load_hme(root, "train"), load_hme(root, "test")
        random.shuffle(hme_train)
        random.shuffle(hme_test)
        train += hme_train[:args.train_n]
        test += hme_test[:args.test_n]
        print(f"HME100K: {len(hme_train)} usable train, {len(hme_test)} usable test; took {len(train)} / {len(test)}")

    print("Our own crops (needs the Memhir server running):")
    ours = our_crops(args.server)
    random.shuffle(ours)
    split = max(1, len(ours) // 4)   # keep a quarter of our crops for testing; they are the ones that matter
    test += ours[:split]
    train += ours[split:]
    write(train, DATA / "train.jsonl")
    write(test, DATA / "test.jsonl")


if __name__ == "__main__":
    main()
