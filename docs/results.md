# Results: the handwriting reader

Date: 2026-11-07. What was trained, on what, what it cost, and how it compares
to the hosted models the app can use. All numbers below are measured from the
logs and result files in `training/` unless marked *estimate*.

## The task

Image in, text out. Each example is one **cropped handwritten math line**
(a JPEG, longest side 640 px) and the target is that line as **plain keyboard
text** (`2x + 4 = 10`, `(x - 1)/(x + 2)`, `sqrt(3)`), not LaTeX: HME100K's
LaTeX labels were converted during data preparation so the reader produces
exactly what the app's SymPy gate parses. Output is 10 to 20 tokens per line.

So for every model the cost is almost entirely **input (image) tokens**; the
text prompt is one sentence and the output is a handful of tokens. Hosted
models sometimes answered in LaTeX anyway; the scorer converts those before
comparing, so they are not penalised for it.

## Data

| | Lines | Source |
|---|---|---|
| Training | **20,016** | 20,000 HME100K + 16 crops from our own phone photos |
| Test (held out) | **1,005** | 1,000 HME100K + 5 of our own crops |

- HME100K: the Hugging Face copy `SoyVitou/Latex-Math-HME100K` (2.3 GB; 151 MB
  of it kept as 21,000 re-encoded JPEGs). Lines were sampled at random
  (seed 7) after dropping chemistry-style labels and LaTeX the converter could
  not express in plain text (`training/prepare_data.py`).
- Our own crops: 21 lines cut from the labelled photos in `test_images/` by
  the bounding boxes the app returned, paired with the **label** text, not
  the model's reading. A quarter of them are held out.
- Train and test never share an image.

## Models trained

All on [Tinker](https://thinkingmachines.ai/tinker/) with the
`tinker-cookbook` supervised loop (`training/train_lora.py`).

| Run | Purpose | Lines | Steps | Cost |
|---|---|---|---|---|
| `smoke-*` | prove the pipeline end to end | 8 | 2 | cents |
| `run-20261107-141351` | first real attempt; data prep was still running, so it saw 16 lines | 16 | 2 | cents |
| **`full-20k`** | **the model** | **20,016** | **2,502** | **$1.88** |

### The model: `full-20k`

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen3.5-4B` (open weights; vision-language) |
| Method | LoRA, rank 16 |
| Renderer | `qwen3_5_disable_thinking` (no thinking tokens; the answer is the text) |
| Prompt | "Read this handwritten math line and write it as plain keyboard text, exactly as written. Reply with the text only." |
| Image size | longest side 640 px (≈ 90 image tokens per line; prompt total 101 to 133 tokens, mean 111) |
| Epochs | 1 (every training line seen once) |
| Batch size | 8 lines |
| Steps | 2,502 |
| Learning rate | 1e-4, linear decay |
| Optimiser | Adam, β1 0.9, β2 0.95, ε 1e-8 |
| Tokens trained | 2,549,811 |
| Train loss (mean NLL per target token) | 0.27 over the first 50 steps → 0.087 over the last 50 |
| Held-out loss at the end | 0.082 NLL (0.091 bits per byte), evaluated every 50 steps on the test set |
| Checkpoints | every 100 steps + final; `tinker://99e96671-ed98-565e-8488-4d2552d03191:train:0/sampler_weights/final` |
| Wall-clock | 2 h 9 min (14:46 → 16:55) |
| **Cost** | **$1.88** = 2.55 M trained tokens × $0.737 / M (Tinker's rate for this model; read from the run's `cost/cumulative_usd`) |

The loss curve is monotone: no sign of over-fitting within one epoch, and the
held-out loss tracks the training loss. A second epoch was not run.

## Reader comparison

Six readers on the same 1,005 held-out lines (`training/compare_readers.py`).
Exact match after normalisation (spaces, case, `²`/`^2`, `×`/`*`, `√`/`sqrt`,
brackets round single tokens, LaTeX → plain); "equiv" adds lines SymPy finds
mathematically equal; CER is character error rate; intervals are Wilson 95%.

| Reader | Weights | HME100K exact (n=1000) | 95% CI | Equiv | CER | Our crops (n=5) |
|---|---|---|---|---|---|---|
| **Qwen3.5-4B + LoRA `full-20k`** | open | **76.5%** | [73.8, 79.0] | 76.7% | 0.036 | 4/5 |
| Gemini 3.6 Flash (the app's reader) | closed | 57.9% | [54.8, 60.9] | 58.6% | 0.119 | 3/5 |
| Qwen3.5-4B base (no fine-tune) | open | 52.0% | [48.9, 55.1] | 52.8% | 0.113 | 4/5 |
| Gemini 3.5 Flash-lite (the app's fallback) | closed | 51.1% | [48.0, 54.2] | 51.9% | 0.171 | 4/5 |
| Claude Sonnet 5.5 | closed | 49.1% | [46.0, 52.2] | 50.6% | 0.662 | 5/5 |

Fine-tuning moved the 4B model from 52.0% to 76.5% (+24.5 points) and past the
app's own reader by 18.6 points; the intervals do not overlap. The error mix
changed as well: the base model's largest bucket after "other" was
*fraction bar / bracket* (119 misses); the LoRA has 21.

### What the comparison cost (1,005 lines per reader)

| Reader | Input tokens | Output tokens | Price basis (per M tokens) | Cost |
|---|---|---|---|---|
| Qwen3.5-4B base (Tinker) | ~111,800 | ~15,600 | $0.33 prefill / $1.005 sample | **$0.05** *estimate*¹ |
| Qwen3.5-4B + LoRA (Tinker) | ~111,800 | ~15,600 | same | **$0.05** *estimate*¹ |
| Gemini 3.5 Flash-lite | 1,108,823 | 15,157 | $0.30 / $2.50 | **$0.37** |
| Gemini 3.6 Flash | 1,108,823 | 13,289 | $0.75 / $3.75 (later list) · $1.50 / $7.50 (July launch) | **$0.88** · $1.76 |
| Claude Sonnet 5.5 | 82,415 | 19,383 | $2 / $10 | **$0.36** |

¹ The Tinker rows were run before token usage was being logged; the token
counts are the measured prompt length (mean 111 tokens per line, from the same
renderer) and the target length (mean 16), priced at the rates in the training
log. The other three rows are token counts the APIs reported.

Why a line costs ten times more on Gemini than on Claude or Qwen: Gemini
charges about **1,100 image tokens** for one of these small crops (fixed
tiling), Claude about **80**, and Qwen's image processor about **90**. Output
tokens are the same handful everywhere.

### Total spend

| | |
|---|---|
| Data preparation | $0 (local) |
| Training: smoke + partial runs | < $0.05 |
| Training: `full-20k` | $1.88 |
| Reader comparison, five rows | $1.71 (with 3.6 Flash at the later list price; $2.59 at the launch price) |
| Earlier spot evaluations (295 base lines, 45 Gemini lines, …) | < $0.20 |
| **Everything in this document** | **≈ $3.9** (≈ $4.7 at the launch price) |

## Round 2 and the time it all took

Round 2 continued from round 1's weights on 36,000 new lines (8,500 unused
HME100K lines, 21,000 MathWriting, 6,500 synthetic; the same LoRA rank 16,
lr 1e-4 linear, batch 16, one pass). Tinker's free checkpoint storage filled
at step 2,101 of 2,250 and closed the run; the learning rate was already at
6.6e-6, so checkpoint `002100` is the round-2 model. It is kept as a PEFT
adapter in `training/adapter/round2-002100/` (139 MB).

| Test set (n = 1,000 each) | Gemini 3.6 Flash | Round 1 LoRA | Round 2 LoRA |
|---|---|---|---|
| HME100K held-out (in domain for both LoRAs) | 57.9% | 76.5% | **78.3%** [75.6, 80.7] |
| MathWriting (stylus ink; round 1 never saw it) | 58.5% | 49.2% [46.1, 52.3] | **79.6%** [77.0, 82.0] |
| Synthetic, 28 handwriting fonts | 88.8% | 85.1% [82.8, 87.2] | **98.8%** [97.9, 99.3] |

The MathWriting row is the one that answers "it only wins on its own data":
round 1, which never saw stylus ink, reads it worse than Gemini (49% vs 58%);
round 2, which trained on 21,000 MathWriting lines (different images, held-out
test), reads it at 80%, twenty-one points above Gemini. On the synthetic set
(whose fonts round 2 trained on) it reads 99%; round 1, which never saw a
rendered font, still reads 85%, close to Gemini's 89%.

## Round 3: the rest of the data

Round 3 continued from round 2's `002100` weights over the 49,000 lines of
`train2.jsonl` that round 2 had not reached (23,000 HME100K, 17,000
MathWriting, 8,600 synthetic; same rank, batch and schedule). The laptop lost
its network at step 1,741 of 3,063 and Tinker closed the session after three
minutes without a heartbeat; the run resumed from the step-1,500 checkpoint on
exactly the 25,000 lines it had not seen (the shuffle is seeded), at the
learning rate the schedule had reached (5e-5), and finished. Every line in the
85,000-line file has now been seen once. Held-out loss: 0.078 NLL (round 2:
0.082). The final adapter is `tinker://751d1c95-a557-5c62-9c03-c516bf55aa2d:train:0/sampler_weights/final`,
kept in `training/adapter/round3-final/` and on the Hugging Face Hub
(`luel/memhir-handwriting-qwen3.5-4b-lora`, round 2 on the `round2` branch).

| Test set (n = 1,000 each) | Gemini 3.6 Flash | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| HME100K held-out | 57.9% | 76.5% | 78.3% | **78.7%** [76.1, 81.1] |
| MathWriting (stylus ink) | 58.5% | 49.2% | 79.6% | **83.0%** [80.5, 85.2] |
| Synthetic, 28 fonts | 88.8% | 85.1% | 98.8% | **99.2%** [98.4, 99.6] |

Doubling the volume of the same three sources moved MathWriting by 3.4 points
and HME100K by 0.4; the intervals of rounds 2 and 3 overlap on every row. The
large gains came from adding a new kind of handwriting (round 2), not from more
of the same, so training stopped here. Round 3 cost $4.92 for 3 h 55 min of
training (two sessions) and about $0.15 for the three-set evaluation, which
now samples 16 lines at a time and takes ten minutes.

## Round 4: a bigger base model

The same recipe on Qwen3.5-9B, from the base model, over every line once
(105,016 lines: `train_all.jsonl`, batch 32, lr 1e-4 linear, rank 16, one
pass). It ran 6 h 20 min without interruption and cost $19.44 (Tinker's 9B
training rate is $1.463 per million tokens, double the 4B's). Held-out loss at
the end: 0.067 NLL (4B round 3: 0.078). Adapter:
`tinker://b9636761-dd66-5b77-b62d-f5cb6f7ebd23:train:0/sampler_weights/final`,
kept in `training/adapter/round4-9b/` (181 MB).

| Test set (n = 1,000 each) | Gemini 3.6 Flash | 4B round 3 | 9B round 4 |
|---|---|---|---|
| HME100K held-out | 57.9% | 78.7% [76.1, 81.1] | **80.9%** [78.3, 83.2] |
| MathWriting (stylus ink) | 58.5% | 83.0% [80.5, 85.2] | **85.3%** [83.0, 87.4] |
| Synthetic, 28 fonts | 88.8% | 99.2% [98.4, 99.6] | **99.6%** [99.0, 99.8] |

Two to three points on every set, at four times the training cost of round 3
and a model twice the size to serve. The remaining misses are the same kinds
as before (digits, fraction bars and brackets, and HME100K lines whose ground
truth is itself odd), so the next gains are more likely to come from higher
input resolution and from the user's own handwriting than from size. The 9B
evaluation took ten minutes and about $0.40 at 16 reads at a time.

### Time and cost

| Step | Wall-clock | Cost |
|---|---|---|
| Round 1 data: download the HF copy of HME100K, convert 21,000 lines, crop our photos | ~15 min | $0 |
| Round 1 training: 20,016 lines, 2,502 steps | 2 h 08 min (14:46 to 16:55, 7 Nov) | $1.88 |
| Round 1 comparison: 5 readers x 1,005 lines (the three hosted rows in parallel) | ~1 h 10 min | $1.71 |
| Round 2 data: 21,000 synthetic lines rendered, MathWriting downloaded (1.2 GB), 85,000-line train2 assembled | ~25 min (03:30 to 03:55, 8 Nov) | $0 |
| Batch-size benchmark (20 steps) | 2 min | $0.03 |
| Round 2 training: 36,000 lines, 2,101 steps at batch 16 | 2 h 12 min (04:04 to 06:16, 8 Nov) | $3.13 |
| Gemini baseline on the two new test sets | ~35 min | $1.74 |
| Round 2 comparison: both LoRAs on three test sets (two terminals in parallel) | ~1 h 45 min | ~$0.25 |
| Round 3 training: 49,000 lines in two sessions (network drop at step 1,741; resumed from step 1,500) | 1 h 51 min + 2 h 04 min (8 to 9 Nov) | $4.92 |
| Round 3 evaluation: three test sets, 16 reads at a time | 10 min | ~$0.15 |
| Round 4 training: Qwen3.5-9B, all 105,016 lines, batch 32 | 6 h 20 min (18:56 9 Nov to 01:16 10 Nov) | $19.44 |
| Round 4 evaluation: three test sets | 10 min | ~$0.40 |
| **Total** | **~18 h 05 min of machine time** | **~$33.65** |

Checkpoint housekeeping: Tinker's free tier holds a limited number of
checkpoints; the per-100-step saves of both runs (96 files) were deleted
afterwards, keeping round 1 `final`, round 2 `002100`, round 3 `final` and round 4 `final`.

## How to read the numbers

- The LoRA was trained on 20,000 lines from the same dataset it is tested on,
  so it learned HME100K's text conventions. The hosted models are zero-shot and
  lose points on notation the scorer does not fold (`4x6` for `4 * 6`,
  spacing, bracket style) and on ground-truth lines that are themselves
  garbled in the dataset. The gap over Gemini is therefore an **upper bound**;
  the direction is not in doubt.
- Claude's high CER (0.66) comes from a few dozen lines where it described the
  picture ("The image shows a small 6 above…") instead of transcribing it.
  Those count as wrong, as they should.
- Five crops from our own photos cannot rank readers (every interval spans
  40 points). They show that nothing is broken on real phone photos, no more.
- Exact match is strict: a reading that is right except for one bracket is a
  miss. "Equiv" (SymPy) recovers some of those; the rest of the gap between
  exact and equiv is readings that parse to a different expression.

## Reproduce

    cd training && source .venv/bin/activate
    python prepare_data.py --hf SoyVitou/Latex-Math-HME100K --train-n 20000 --test-n 1000
    python train_lora.py --model Qwen/Qwen3.5-4B --rank 16 --epochs 1 --lr 1e-4 --batch 8 --run-name full-20k
    python compare_readers.py --reader base --reader lora:<sampler path> \
        --reader gemini:gemini-3.6-flash --reader gemini:gemini-3.5-flash-lite \
        --reader claude:claude-sonnet-5-5 --limit 1000
    python compare_readers.py --score-only     # tables, cost lines and the total, from results/

Per-line outputs for every reader are in `training/results/*.jsonl`
(image, truth, guess, source, and token usage where the API reported it).
