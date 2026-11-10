"""Transcription benchmark: several readers on the same held-out line crops.

Readers (pick with --reader, repeatable):
    base            Qwen3.5-4B with no training (Tinker sampling of the base model)
    lora:<path>     the fine-tuned adapter, e.g. lora:tinker://.../sampler_weights/final
    gemini:<model>  Gemini via the google-genai SDK with a transcription-only prompt
                    (the same instruction the LoRA was trained on), e.g. gemini:gemini-3.6-flash
    claude:<model>  Claude via the anthropic SDK, e.g. claude:claude-sonnet-5-5   (ANTHROPIC_API_KEY)
    openai:<model>  an OpenAI model via the openai SDK, e.g. openai:<model id>    (OPENAI_API_KEY)

Every reader's outputs are saved to results/<reader>.jsonl, so tables can be
re-scored (--score-only) without sampling again.

Metrics per reader, for HME100K held-out lines and for our own crops separately:
    exact      normalised exact match, with a Wilson 95% interval
    equiv      SymPy says the reading is equivalent to the truth (lenient: x = 4 + 4 passes for x = 8)
    CER        character error rate
    error types among the misses: sign, dropped coefficient, exponent, fraction bar,
               extra/missing line, other

Usage:
    export TINKER_API_KEY=... GEMINI_API_KEY=...   (GEMINI_API_KEY is also read from ../.env)
    python compare_readers.py --reader base --reader lora:tinker://... --reader gemini:gemini-3.6-flash --limit 1000
    python compare_readers.py --score-only
"""

import argparse
import asyncio
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONCURRENCY = 16   # Tinker reads sampled at once (base and lora readers)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from eval import PROMPT, cer, load_jsonl, renderer_name, squash  # noqa: E402

# ------------------------------------------------------------------ usage (tokens reported by each API, for the cost line)

USAGE = {"input": 0, "output": 0, "calls": 0}
TOTAL = {"usd": 0.0, "unpriced": [], "calls": 0}
# list prices per million tokens where known; others print tokens only
PRICES = {"claude-sonnet-5-5": (2.0, 10.0), "tinker": (0.33, 1.005),
          "gemini-3.5-flash-lite": (0.30, 2.50),   # list price, Nov 2026
          "gemini-3.6-flash": (0.75, 3.75)}        # later list price; the July 2026 launch price was 1.50 / 7.50


def note_usage(inp: int, out: int) -> None:
    USAGE["input"] += inp or 0
    USAGE["output"] += out or 0
    USAGE["calls"] += 1


def usage_line(spec: str) -> str:
    if not USAGE["calls"]:
        return ""
    key = next((k for k in PRICES if k != "tinker" and k in spec), "tinker" if spec.startswith(("base", "lora")) else spec)
    price = PRICES.get(key)
    TOTAL["calls"] += USAGE["calls"]
    if price:
        usd = (USAGE["input"] * price[0] + USAGE["output"] * price[1]) / 1e6
        TOTAL["usd"] += usd
        cost = f"  ~${usd:.2f} at list price"
    else:
        TOTAL["unpriced"].append(f"{key}: {USAGE['input']:,} in / {USAGE['output']:,} out")
        cost = "  (no list price on file)"
    return f"{'':<34} {'':<8} usage: {USAGE['calls']} calls, {USAGE['input']:,} input + {USAGE['output']:,} output tokens{cost}"


# ------------------------------------------------------------------ readers


async def base_reader(base_model: str, image_side: int = 640):
    import tinker
    from tinker import types
    from PIL import Image, ImageOps
    from tinker_cookbook.image_processing_utils import get_image_processor, resize_image
    from tinker_cookbook.renderers import ImagePart, Message, TextPart, get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    renderer = get_renderer(name=renderer_name(base_model), tokenizer=get_tokenizer(base_model), image_processor=get_image_processor(base_model))
    sampling = await tinker.ServiceClient().create_sampling_client(base_model=base_model)
    params = types.SamplingParams(max_tokens=64, temperature=0.0, stop=renderer.get_stop_sequences())

    async def read(image: Path) -> str:
        pil = resize_image(ImageOps.exif_transpose(Image.open(image)).convert("RGB"), max_size=image_side)
        prompt = renderer.build_generation_prompt([Message(role="user", content=[ImagePart(type="image", image=pil), TextPart(type="text", text=PROMPT)])])
        result = await sampling.sample(prompt=prompt, num_samples=1, sampling_params=params)
        note_usage(prompt.length, len(result.sequences[0].tokens))
        return get_text_content(renderer.parse_response(result.sequences[0].tokens)[0]).strip()
    return read


async def lora_reader(model_path: str, base_model: str, image_side: int = 640):
    from eval import tinker_reader
    return await tinker_reader(model_path, base_model, image_side)


def gemini_reader(model: str):
    import os
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types
    load_dotenv(HERE.parent / ".env")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=30000))

    thinking = {} if "lite" in model else {"thinking_config": types.ThinkingConfig(thinking_budget=0)}   # flash-lite rejects a budget

    async def read(image: Path) -> str:
        part = types.Part.from_bytes(data=image.read_bytes(), mime_type="image/jpeg")
        for attempt in range(3):
            try:
                r = client.models.generate_content(model=model, contents=[part, PROMPT],
                                                   config=types.GenerateContentConfig(temperature=0, **thinking))
                if r.usage_metadata:
                    note_usage(r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count)
                return (r.text or "").strip().splitlines()[0] if (r.text or "").strip() else ""
            except Exception as exc:
                print(f"    {model}: attempt {attempt + 1} failed ({str(exc)[:60]})")
                await asyncio.sleep(5)
        return ""
    return read

def claude_reader(model: str):
    """Claude reads the crop. Server-side refusal fallback is on by default (the skill's recommendation)."""
    import base64
    import anthropic
    from dotenv import load_dotenv
    load_dotenv(HERE.parent / ".env")
    client = anthropic.Anthropic()

    async def read(image: Path) -> str:
        data = base64.standard_b64encode(image.read_bytes()).decode("utf-8")
        for attempt in range(3):
            try:
                response = client.beta.messages.create(
                    model=model, max_tokens=256,
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                    output_config={"effort": "low"},
                    messages=[{"role": "user", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
                        {"type": "text", "text": PROMPT},
                    ]}],
                )
                note_usage(response.usage.input_tokens, response.usage.output_tokens)
                if response.stop_reason == "refusal":
                    return ""
                text = next((b.text for b in response.content if b.type == "text"), "")
                return text.strip().splitlines()[0] if text.strip() else ""
            except anthropic.RateLimitError:
                await asyncio.sleep(10)
            except anthropic.APIStatusError as exc:
                if exc.status_code < 500:
                    print(f"    {model}: {exc.status_code} {exc.message[:80]}")
                    return ""
                await asyncio.sleep(5)
            except anthropic.APIConnectionError:
                await asyncio.sleep(5)
        return ""
    return read


def openai_reader(model: str):
    import base64
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(HERE.parent / ".env")
    client = OpenAI()

    async def read(image: Path) -> str:
        data = base64.standard_b64encode(image.read_bytes()).decode("utf-8")
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model, max_completion_tokens=256,
                    messages=[{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
                        {"type": "text", "text": PROMPT},
                    ]}],
                )
                if response.usage:
                    note_usage(response.usage.prompt_tokens, response.usage.completion_tokens)
                text = (response.choices[0].message.content or "").strip()
                return text.splitlines()[0] if text else ""
            except Exception as exc:
                print(f"    {model}: attempt {attempt + 1} failed ({str(exc)[:80]})")
                await asyncio.sleep(5)
        return ""
    return read


# ------------------------------------------------------------------ scoring


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def equivalent(truth: str, guess: str) -> bool:
    """SymPy: does the reading mean the same as the truth? (equations: same solutions; expressions: equal)"""
    from main import follows, parse_line
    try:
        a, b = parse_line(truth), parse_line(guess)
        return bool(a and b and follows(a, b) is True)
    except Exception:   # SymPy gives up on some readings (limits it cannot take, huge powers); not equivalent
        return False


def error_type(truth: str, guess: str) -> str:
    t, g = squash(truth), squash(guess)
    if not g:
        return "empty"
    if "\n" in guess.strip():
        return "extra line"
    if len(g) > 1.6 * len(t):
        return "rewritten"
    if len(g) < 0.6 * len(t):
        return "missing part"
    strip_signs = lambda s: re.sub(r"[+\-]", "", s)
    if strip_signs(t) == strip_signs(g):
        return "sign"
    strip_exp = lambda s: re.sub(r"\^\d+", "", s)
    if strip_exp(t) == strip_exp(g):
        return "exponent"
    if t.count("/") != g.count("/") or t.count("(") != g.count("("):
        return "fraction bar / bracket"
    if re.sub(r"(?<![0-9])\d+(?=[a-z])", "", t) == re.sub(r"(?<![0-9])\d+(?=[a-z])", "", g):
        return "dropped or changed coefficient"
    if re.sub(r"\d", "#", t) == re.sub(r"\d", "#", g):
        return "digit"
    return "other"


def score(rows: list[dict], guesses: list[str], name: str) -> None:
    for source in sorted({r["source"] for r in rows}, key=lambda s: (s != "ours", s)):
        pairs = [(r["text"], g) for r, g in zip(rows, guesses) if r["source"] == source]
        if not pairs:
            continue
        n = len(pairs)
        exact = sum(squash(t) == squash(g) for t, g in pairs)
        equiv = sum(squash(t) == squash(g) or equivalent(t, g) for t, g in pairs)
        mean_cer = sum(cer(t, g) for t, g in pairs) / n
        lo, hi = wilson(exact, n)
        print(f"{name:<34} {source:<8} n={n:<5} exact {exact}/{n} = {100 * exact / n:4.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]"
              f"   equiv {100 * equiv / n:4.1f}%   CER {mean_cer:.3f}")
        kinds = Counter(error_type(t, g) for t, g in pairs if squash(t) != squash(g))
        if kinds:
            print(f"{'':<34} {'':<8} misses: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))

# ------------------------------------------------------------------ main


def reader_file(spec: str) -> Path:
    return RESULTS / (re.sub(r"[^a-zA-Z0-9.-]+", "_", spec) + ".jsonl")


async def run_reader(spec: str, rows: list[dict], base_model: str, pause: float, image_side: int = 640) -> list[str]:
    out = reader_file(spec)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done[r["image"]] = r["guess"]
    todo = [r for r in rows if r["image"] not in done]
    print(f"== {spec}: {len(done)} already saved, {len(todo)} to read")
    if todo:
        kind, _, arg = spec.partition(":")
        readers = {"base": lambda: base_reader(base_model, image_side), "lora": lambda: lora_reader(arg, base_model, image_side)}
        if kind in readers:
            read = await readers[kind]()
        else:
            read = {"gemini": gemini_reader, "claude": claude_reader, "openai": openai_reader}[kind](arg)
        with out.open("a") as f:
            if kind in readers:
                # Tinker samples many prompts at once; read in chunks of CONCURRENCY. Token counts are
                # recorded per chunk and split evenly across its rows, so the saved totals stay exact.
                for start in range(0, len(todo), CONCURRENCY):
                    chunk = todo[start:start + CONCURRENCY]
                    before = dict(USAGE)
                    guesses = await asyncio.gather(*(read(HERE / row["image"]) for row in chunk))
                    inp, outp = (USAGE["input"] - before["input"]) / len(chunk), (USAGE["output"] - before["output"]) / len(chunk)
                    for row, guess in zip(chunk, guesses):
                        done[row["image"]] = guess
                        f.write(json.dumps({"image": row["image"], "truth": row["text"], "guess": guess, "source": row["source"],
                                            "in": round(inp), "out": round(outp)}, ensure_ascii=False) + "\n")
                    f.flush()
                    n = start + len(chunk)
                    if n % 100 < CONCURRENCY or n == len(todo):
                        print(f"   {n}/{len(todo)}  (last: {chunk[-1]['text'][:24]!r} -> {guesses[-1][:24]!r})", flush=True)
                return [done.get(r["image"], "") for r in rows]
            for n, row in enumerate(todo, 1):
                before = dict(USAGE)
                guess = await read(HERE / row["image"])
                done[row["image"]] = guess
                f.write(json.dumps({"image": row["image"], "truth": row["text"], "guess": guess, "source": row["source"],
                                    "in": USAGE["input"] - before["input"], "out": USAGE["output"] - before["output"]}, ensure_ascii=False) + "\n")
                if n % 25 == 0 or n == len(todo):
                    print(f"   {n}/{len(todo)}  (last: {row['text'][:24]!r} -> {guess[:24]!r})", flush=True)
                if kind in ("gemini", "claude", "openai"):
                    await asyncio.sleep(pause)
    return [done.get(r["image"], "") for r in rows]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", action="append", default=[], help="base | lora:<tinker path> | gemini:<model>")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--image-side", type=int, default=640, help="crop size for the Tinker readers; use what the adapter was trained with")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--limit", type=int, default=1000, help="HME100K lines to use (all of our crops are always used)")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between Gemini calls")
    ap.add_argument("--score-only", action="store_true", help="re-score every saved results file")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    rows = load_jsonl(HERE / args.test)
    rows = [r for r in rows if r["source"] == "ours"] + [r for r in rows if r["source"] != "ours"][: args.limit]
    specs = args.reader if not args.score_only else [p.stem for p in sorted(RESULTS.glob("*.jsonl"))]
    print(f"{len(rows)} held-out lines ({sum(r['source'] == 'ours' for r in rows)} ours)\n")
    for spec in specs:
        USAGE.update(input=0, output=0, calls=0)
        if args.score_only:
            saved = {}
            for l in reader_file(spec).read_text().splitlines():
                r = json.loads(l)
                saved[r["image"]] = r["guess"]
                if "in" in r:
                    note_usage(r["in"], r["out"])
            guesses = [saved.get(r["image"], "") for r in rows]
        else:
            guesses = await run_reader(spec, rows, args.base_model, args.pause, args.image_side)
        score(rows, guesses, spec if len(spec) < 34 else spec[:14] + "..." + spec[-16:])
        line = usage_line(spec)
        if line:
            print(line)
        print()


if __name__ == "__main__":
    t = time.time()
    asyncio.run(main())
    print(f"total: {TOTAL['calls']} calls, ~${TOTAL['usd']:.2f} for the priced readers"
          + (f"; unpriced: {'; '.join(TOTAL['unpriced'])}" if TOTAL["unpriced"] else ""))
    print(f"done in {round(time.time() - t)} s")
