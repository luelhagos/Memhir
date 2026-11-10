"""Evaluate a reader on data/test.jsonl: character error rate and exact match,
reported separately for HME100K crops and for our own crops.

    python eval.py --model-path tinker://<run_id>/sampler_weights/final --limit 200
    python eval.py --gemini --limit 200        # baseline: the same crops through the Memhir server's model

The Gemini baseline sends each crop to the running server's /check and takes the
first line it reads back. The number that matters is exact match on "ours".
"""

import argparse
import asyncio
import base64
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = "Read this handwritten math line and write it as plain keyboard text, exactly as written. Reply with the text only."


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


SUPERSCRIPTS = str.maketrans({"²": "^2", "³": "^3", "⁴": "^4", "×": "*", "−": "-", "·": "*", "√": "sqrt", "≠": "!=", "≥": ">=", "≤": "<=", "π": "pi"})


def squash(text: str) -> str:
    """Compare the way the app does: no spaces, lower case, ² and ^2 the same,
    and brackets around a single token ignored ((80)/(100) is 80/100).
    A reader that answers in LaTeX is converted the way the training targets were."""
    text = text.replace("$", "")
    if any(c in text for c in "\\{}"):
        from prepare_data import latex_to_plain, tidy
        plain = latex_to_plain(text)
        text = tidy(plain) if plain else text
    text = "".join(text.translate(SUPERSCRIPTS).split()).lower().replace("∫", "int").replace("÷", "/")
    for _ in range(3):
        text = re.sub(r"\(([0-9a-z.]+)\)", r"\1", text)
    return text


def cer(truth: str, guess: str) -> float:
    """Character error rate: edit distance over the length of the truth (spaces ignored)."""
    a, b = squash(truth), squash(guess)
    if not a:
        return float(bool(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


MODELS_SEEN: dict[str, int] = {}   # which model answered the Gemini baseline, line by line


def gemini_read(server: str, image: Path) -> str:
    body = json.dumps({"image": base64.b64encode(image.read_bytes()).decode()})
    request = urllib.request.Request(f"{server}/check", data=body.encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.load(response)
            MODELS_SEEN[result.get("model", "?")] = MODELS_SEEN.get(result.get("model", "?"), 0) + 1
            lines = result["lines"]
            return lines[0]["text"] if lines else ""
        except urllib.error.HTTPError as exc:
            print(f"  {image.name}: attempt {attempt + 1} refused ({exc.code})")
            import time; time.sleep(6)
    return ""   # counts as a wrong reading


def fit_line(image, line_height: int = 0, max_side: int = 640):
    """Scale a line crop to a fixed height (0 = keep its native size), then cap the long side.
    Training crops are 55 to 130 px tall; the app's phone crops are about 180 px: one scale for both."""
    from PIL import Image
    from tinker_cookbook.image_processing_utils import resize_image
    if line_height and image.size[1] != line_height:
        w, h = image.size
        image = image.resize((max(1, round(w * line_height / h)), line_height), Image.Resampling.LANCZOS)
    return resize_image(image, max_size=max_side)


def renderer_name(base_model: str) -> str:
    """The cookbook renderer for a base model, thinking off: Qwen3.5 or Nemotron 3."""
    return "nemotron3_disable_thinking" if "nemotron" in base_model.lower() else "qwen3_5_disable_thinking"


async def tinker_reader(model_path: str, base_model: str, image_side: int = 640, line_height: int = 0):
    """A reader backed by a Tinker sampling client, prompting exactly as training did."""
    import tinker
    from tinker import types
    from PIL import Image, ImageOps
    from tinker_cookbook.image_processing_utils import get_image_processor, resize_image
    from tinker_cookbook.renderers import ImagePart, Message, TextPart, get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    renderer = get_renderer(name=renderer_name(base_model), tokenizer=get_tokenizer(base_model), image_processor=get_image_processor(base_model))
    sampling = await tinker.ServiceClient().create_sampling_client(model_path=model_path)
    params = types.SamplingParams(max_tokens=64, temperature=0.0, stop=renderer.get_stop_sequences())

    async def read(image: Path) -> str:
        pil = fit_line(ImageOps.exif_transpose(Image.open(image)).convert("RGB"), line_height, image_side)
        prompt = renderer.build_generation_prompt([Message(role="user", content=[ImagePart(type="image", image=pil), TextPart(type="text", text=PROMPT)])])
        result = await sampling.sample(prompt=prompt, num_samples=1, sampling_params=params)
        try:
            from compare_readers import note_usage
            note_usage(prompt.length, len(result.sequences[0].tokens))
        except ImportError:
            pass
        message, _ = renderer.parse_response(result.sequences[0].tokens)
        return get_text_content(message).strip()
    return read


def report(rows: list[dict], guesses: list[str]) -> None:
    for source in sorted({r["source"] for r in rows}, key=lambda s: (s != "ours", s)):
        pairs = [(r["text"], g) for r, g in zip(rows, guesses) if r["source"] == source]
        if not pairs:
            continue
        exact = sum(squash(t) == squash(g) for t, g in pairs)
        mean_cer = sum(cer(t, g) for t, g in pairs) / len(pairs)
        print(f"{source:<8} n={len(pairs):<4} exact match {exact}/{len(pairs)} ({100 * exact / len(pairs):.0f}%)   CER {mean_cer:.3f}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", help="tinker://.../sampler_weights/<name>")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--image-side", type=int, default=640, help="the crop size the adapter was trained with")
    ap.add_argument("--line-height", type=int, default=0, help="scale crops to this height first (what the adapter was trained with; 0 = native)")
    ap.add_argument("--gemini", action="store_true", help="baseline through the Memhir server instead")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--pause", type=float, default=3.0, help="seconds between baseline calls, so the main model is not refused for pace")
    args = ap.parse_args()

    rows = load_jsonl(HERE / args.test)
    ours = [r for r in rows if r["source"] == "ours"]
    rest = [r for r in rows if r["source"] != "ours"][:max(0, args.limit - len(ours))]
    rows = ours + rest   # always include every one of our own crops
    reader = "Gemini via " + args.server if args.gemini else args.model_path
    print(f"evaluating {len(rows)} lines ({len(ours)} ours, {len(rest)} HME100K) with {reader}", flush=True)
    guesses = []
    read = None if args.gemini else await tinker_reader(args.model_path, args.base_model, args.image_side, args.line_height)
    right = 0
    for n, row in enumerate(rows, 1):
        guess = gemini_read(args.server, HERE / row["image"]) if args.gemini else await read(HERE / row["image"])
        if args.gemini:
            await asyncio.sleep(args.pause)
        guesses.append(guess)
        right += squash(guess) == squash(row["text"])
        if n % 10 == 0 or n == len(rows):
            print(f"  {n}/{len(rows)} done, exact so far {right}/{n}", flush=True)
    for row, guess in list(zip(rows, guesses))[:8]:
        print(f"  truth: {row['text']:<30} read: {guess}")
    report(rows, guesses)
    if MODELS_SEEN:
        print("baseline answered by:", ", ".join(f"{m} x{n}" for m, n in MODELS_SEEN.items()))


if __name__ == "__main__":
    asyncio.run(main())
