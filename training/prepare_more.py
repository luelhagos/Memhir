"""More training data for the handwriting reader, without touching the first split.

Adds, as new JSONL files (data/train.jsonl and data/test.jsonl stay as they are):
  - HME100K lines not used in the first split (by image id, so no overlap with train or test)
  - MathWriting-human (Google; touch-screen ink, LaTeX labels, a very different hand) - the
    lines our LaTeX -> plain converter can express
  - the synthetic lines from synth_lines.py

    python prepare_more.py --hme 40000 --mathwriting 30000 --synth 15000
      -> data/train2.jsonl          new training lines only (continue training from full-20k on these)
      -> data/test_mw.jsonl         1,000 held-out MathWriting lines
      -> data/test_synth.jsonl      the synth_test set, if generated (synth_lines.py --out data/synth_test)
"""

import argparse
import json
import random
from pathlib import Path

from prepare_data import CHEMISTRY, latex_to_plain, tidy, write

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def used_ids():
    ids = set()
    for name in ("train.jsonl", "test.jsonl"):
        for row in load_jsonl(DATA / name):
            ids.add(Path(row["image"]).stem)
    return ids


def usable(latex: str, max_len: int = 48):
    if CHEMISTRY.search(latex):
        return None
    plain = latex_to_plain(latex)
    if not plain or len(plain) > max_len:
        return None
    return tidy(plain)


def more_hme(n: int, seed: int):
    import datasets
    skip = used_ids()
    out = DATA / "hme_images"
    out.mkdir(parents=True, exist_ok=True)
    ds = datasets.load_dataset("SoyVitou/Latex-Math-HME100K", split="train").shuffle(seed=seed)
    rows, scanned = [], 0
    for ex in ds:
        scanned += 1
        if len(rows) >= n:
            break
        if str(ex["id"]) in skip:
            continue
        text = usable(ex["text"])
        if not text:
            continue
        path = out / f"{ex['id']}.jpg"
        if not path.exists():
            ex["image"].convert("RGB").save(path, quality=90)
        rows.append({"image": str(path.relative_to(HERE)), "text": text, "source": "hme100k"})
    print(f"HME100K: {len(rows)} new lines from {scanned} scanned ({len(skip)} ids already used were skipped)")
    return rows


def mathwriting(n: int, test_n: int, seed: int):
    import datasets
    out = DATA / "mw_images"
    out.mkdir(parents=True, exist_ok=True)
    ds = datasets.load_dataset("deepcopy/MathWriting-human", split="train").shuffle(seed=seed)
    rows, scanned = [], 0
    for ex in ds:
        scanned += 1
        if len(rows) >= n + test_n:
            break
        text = usable(ex["latex"])
        if not text or not any(c.isdigit() or c in "xyzabnt" for c in text):
            continue
        path = out / f"{ex['sample_id']}.jpg"
        if not path.exists():
            img = ex["image"].convert("RGB")
            if max(img.size) > 900:
                img.thumbnail((900, 900))
            img.save(path, quality=90)
        rows.append({"image": str(path.relative_to(HERE)), "text": text, "source": "mathwriting"})
    print(f"MathWriting: {len(rows)} lines from {scanned} scanned")
    return rows[test_n:], rows[:test_n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hme", type=int, default=40000)
    ap.add_argument("--mathwriting", type=int, default=30000)
    ap.add_argument("--mw-test", type=int, default=1000)
    ap.add_argument("--synth", type=int, default=15000, help="lines from data/synth.jsonl to include")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    random.seed(args.seed)
    train = []
    if args.hme:
        train += more_hme(args.hme, args.seed)
    if args.mathwriting:
        mw_train, mw_test = mathwriting(args.mathwriting, args.mw_test, args.seed)
        train += mw_train
        write(mw_test, DATA / "test_mw.jsonl")
    synth = load_jsonl(DATA / "synth.jsonl")
    if args.synth and synth:
        random.shuffle(synth)
        train += synth[:args.synth]
    synth_test = load_jsonl(DATA / "synth_test.jsonl")
    if synth_test:
        write(synth_test, DATA / "test_synth.jsonl")
    random.shuffle(train)
    write(train, DATA / "train2.jsonl")
    from collections import Counter
    print("train2 by source:", dict(Counter(r["source"] for r in train)))


if __name__ == "__main__":
    main()
