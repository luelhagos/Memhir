# Training the handwriting reader

A small open vision-language model (Qwen3.5-4B, LoRA rank 16) fine-tuned to
turn a photo crop of one handwritten math line into plain text such as
`3x = 10 - 5`. It backs up or replaces the transcription step; judging
(verdicts, the SymPy gate) is unchanged. Training runs on
[Tinker](https://thinkingmachines.ai/tinker/); the laptop only prepares data
and scores results, so a CPU is enough. Results, parameters and costs:
[`../docs/results.md`](../docs/results.md).

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build first, before tinker-cookbook
    pip install -r requirements.txt
    export TINKER_API_KEY=...        # GEMINI_API_KEY is read from ../.env for the Gemini baseline

## Data

| Source | What | Script |
|---|---|---|
| HME100K | 99,109 handwritten lines with LaTeX labels (Hugging Face `SoyVitou/Latex-Math-HME100K`), converted to plain keyboard text | `prepare_data.py --hf …` |
| MathWriting | Google's 230k touch-screen expressions (`deepcopy/MathWriting-human`); the algebra-like subset | `prepare_more.py --mathwriting N` |
| Synthetic | lines a student writes while solving, rendered in 28 handwriting fonts with jitter, slant, pen, paper, blur, light | `synth_lines.py --n N` |
| Own crops | lines cut from labelled phone photos by the app's own boxes, paired with the label | `prepare_data.py` (server running) |

    python prepare_data.py --hf SoyVitou/Latex-Math-HME100K --train-n 20000 --test-n 1000     # round 1: data/train.jsonl, data/test.jsonl
    python synth_lines.py --n 20000 --out data/synth && python synth_lines.py --n 1000 --out data/synth_test --seed 99
    python prepare_more.py --hme 40000 --mathwriting 30000 --synth 15000                    # round 2: data/train2.jsonl + two more test sets

Train and test never share an image; round 2 excludes every id round 1 used.

## Train

    python train_lora.py --model Qwen/Qwen3.5-4B --rank 16 --epochs 1 --lr 1e-4 --batch 8 --run-name round1
    python train_lora.py --train data/train2.jsonl --limit 36000 --batch 16 --run-name round2 \
        --resume-from tinker://<round1 run>/weights/final                                  # continue on new lines only

Checkpoints are saved every 100 steps under `logs/<run>/`. Tinker's free tier
caps checkpoint storage; `tinker checkpoint list` / `delete` manages it, and
`tinker checkpoint download tinker://<run>/weights/<step> --output adapter/<name>`
exports a checkpoint as a standard PEFT adapter.

## Evaluate

    python compare_readers.py --test data/test.jsonl --limit 1000 \
        --reader base --reader lora:tinker://<run>/sampler_weights/final \
        --reader gemini:gemini-3.6-flash --reader claude:claude-sonnet-5-5
    python compare_readers.py --score-only          # tables, per-reader token usage and cost, from results/

Reports exact match after normalisation (spaces, case, `²`/`^2`, `×`/`*`,
`√`/`sqrt`, LaTeX converted), SymPy equivalence, character error rate, Wilson
95% intervals, and the kinds of misses. Each reader's answers are saved per
image in `results/` and resumed, so readers can run in separate terminals.

## Use the reader in the app

    python serve_reader.py --model-path tinker://<run>/sampler_weights/<name>    # serves POST /read on :8001

With `MEMHIR_READER_URL=http://127.0.0.1:8001` the app re-reads every line's box
with the fine-tuned reader and, where its reading differs, re-judges from that
text. The page's Model selector then offers "+ Qwen3.5-4B (custom)".

## The step judge

`judge/` holds a text-only companion: a generator of step-by-step solutions
with planted mistakes (checked with SymPy), a LoRA fine-tune that turns the
lines of a page into verdicts, and a scorer.

    python judge/gen_judge_data.py --n 20000 --out data/judge_train.jsonl --seed 1
    python judge/gen_judge_data.py --n 1000  --out data/judge_test.jsonl  --seed 2
    python judge/train_judge.py --train data/judge_train.jsonl --test data/judge_test.jsonl --model Qwen/Qwen3.5-9B --batch 16 --run-name judge-9b
    python judge/eval_judge.py --model-path tinker://<run>/sampler_weights/final --base-model Qwen/Qwen3.5-9B --limit 500
