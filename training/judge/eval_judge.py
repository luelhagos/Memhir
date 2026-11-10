"""Score a judge on data/judge_test.jsonl (and, with --real, on the labelled test images' transcriptions).

    python judge/eval_judge.py --model-path tinker://<run>/sampler_weights/final --base-model Qwen/Qwen3.5-9B --limit 500
    python judge/eval_judge.py --rejudge http://127.0.0.1:8000 --limit 200     # the app's model (Gemini) through POST /rejudge

Metrics: per-line verdict accuracy; for pages with a planted mistake, whether the
error is flagged on the right line (hit), earlier/later (miss) or not at all; the
mistake category on hits; JSON parse failures.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "judge"))
from eval import renderer_name  # noqa: E402

VERDICTS = ("correct", "error", "consistent")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


async def tinker_judge(model_path, base_model):
    import tinker
    from tinker import types
    from tinker_cookbook.renderers import Message, get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    renderer = get_renderer(name=renderer_name(base_model), tokenizer=get_tokenizer(base_model))
    sampling = await tinker.ServiceClient().create_sampling_client(model_path=model_path)
    params = types.SamplingParams(max_tokens=700, temperature=0.0, stop=renderer.get_stop_sequences())

    async def judge(prompt: str) -> str:
        p = renderer.build_generation_prompt([Message(role="user", content=prompt)])
        r = await sampling.sample(prompt=p, num_samples=1, sampling_params=params)
        return get_text_content(renderer.parse_response(r.sequences[0].tokens)[0]).strip()
    return judge


def rejudge_judge(server: str):
    """The app's own judging (Gemini + SymPy) on confirmed text, via POST /rejudge."""
    import urllib.request
    from gen_judge_data import PROMPT

    async def judge(prompt: str) -> str:
        lines = [l.split(". ", 1)[1] for l in prompt[len(PROMPT):].splitlines() if ". " in l]
        req = urllib.request.Request(server + "/rejudge", data=json.dumps({"lines": lines}).encode(), headers={"Content-Type": "application/json"})
        d = json.load(await asyncio.get_event_loop().run_in_executor(None, lambda: urllib.request.urlopen(req, timeout=120)))
        return json.dumps({"lines": [{"index": l["index"], "verdict": l["verdict"], "mistake": l.get("mistake", "none")} for l in d["lines"]], "summary": d.get("summary", "")})
    return judge


def score(rows, outputs):
    c = Counter()
    for row, out in zip(rows, outputs):
        truth = json.loads(row["response"])["lines"]
        try:
            got = json.loads(out)["lines"]
            gv = {int(l["index"]): l for l in got}
        except Exception:
            c["parse_fail"] += 1
            c["lines"] += len(truth)
            continue
        for t in truth:
            c["lines"] += 1
            g = gv.get(t["index"], {})
            if g.get("verdict") == t["verdict"]:
                c["verdict_ok"] += 1
            c[f"true_{t['verdict']}"] += 1
            if g.get("verdict") == t["verdict"]:
                c[f"ok_{t['verdict']}"] += 1
        err_true = [t["index"] for t in truth if t["verdict"] == "error"]
        err_got = [i for i, l in gv.items() if l.get("verdict") == "error"]
        if err_true:
            c["pages_with_error"] += 1
            if err_got == err_true:
                c["error_exact"] += 1
                if all(gv[i].get("mistake") == next(t["mistake"] for t in truth if t["index"] == i) for i in err_true):
                    c["mistake_ok"] += 1
            elif not err_got:
                c["error_missed"] += 1
            else:
                c["error_wrong_line"] += 1
        else:
            c["clean_pages"] += 1
            if not err_got:
                c["clean_ok"] += 1
    return c


def report(name, c):
    print(f"== {name}")
    print(f"   line verdicts: {c['verdict_ok']}/{c['lines']} = {100 * c['verdict_ok'] / max(1, c['lines']):.1f}%   "
          + "  ".join(f"{v} {100 * c[f'ok_{v}'] / max(1, c[f'true_{v}']):.0f}%" for v in VERDICTS))
    n = c["pages_with_error"]
    print(f"   pages with a mistake: {n}; flagged on the right line {c['error_exact']} ({100 * c['error_exact'] / max(1, n):.0f}%), "
          f"wrong line {c['error_wrong_line']}, missed {c['error_missed']}; category right on hits {c['mistake_ok']}/{max(1, c['error_exact'])}")
    print(f"   clean pages left alone: {c['clean_ok']}/{c['clean_pages']};  JSON parse failures: {c['parse_fail']}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--rejudge", help="score the app's judge instead: server URL")
    ap.add_argument("--test", default="data/judge_test.jsonl")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--save", help="write the raw outputs here (jsonl)")
    args = ap.parse_args()
    rows = load_jsonl(HERE / args.test)[: args.limit]
    judge = rejudge_judge(args.rejudge) if args.rejudge else await tinker_judge(args.model_path, args.base_model)
    sem = asyncio.Semaphore(1 if args.rejudge else args.concurrency)

    async def one(row):
        async with sem:
            try:
                return await judge(row["prompt"])
            except Exception as exc:
                return f"ERROR {exc}"
    outputs = await asyncio.gather(*(one(r) for r in rows))
    if args.save:
        with open(args.save, "w") as f:
            for r, o in zip(rows, outputs):
                f.write(json.dumps({"prompt": r["prompt"], "truth": r["response"], "output": o}, ensure_ascii=False) + "\n")
    report(args.rejudge or args.model_path, score(rows, outputs))


if __name__ == "__main__":
    asyncio.run(main())
