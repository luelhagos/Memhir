# Reader comparison, 2026-11-07

| Reader | HME100K exact (n=1000, 95% CI) | SymPy-equivalent | CER | Our crops (n=5) | Cost for the 1,005 lines |
|---|---|---|---|---|---|
| Qwen3.5-4B + LoRA (ours, 20k lines, 1 epoch) | **76.5%** [73.8, 79.0] | 76.7% | 0.036 | 4/5 | ~$0.07 (Tinker) |
| Gemini 3.6 Flash (the app's reader) | 57.9% [54.8, 60.9] | 58.6% | 0.119 | 3/5 | 1.11M input tokens |
| Qwen3.5-4B base (no fine-tune) | 52.0% [48.9, 55.1] | 52.8% | 0.113 | 4/5 | ~$0.07 (Tinker) |
| Gemini 3.5 Flash-lite (the app's fallback) | 51.1% [48.0, 54.2] | 51.9% | 0.171 | 4/5 | 1.11M input tokens |
| Claude Sonnet 5.5 | 49.1% [46.0, 52.2] | 50.6% | 0.662 | 5/5 | $0.36 |

How to read it: the LoRA was trained on 20,000 HME100K lines and tested on
1,000 held-out ones, so it learned the dataset's exact text conventions; the
hosted models are zero-shot and lose points on notation the scorer does not
fold (`4x6` for `4 * 6`, spacing, brackets) and on ground-truth lines that are
themselves garbled. The 25-point gap over the app's own reader is therefore an
upper bound; the direction is not in doubt (non-overlapping intervals). Claude's
high CER comes from a few dozen lines where it described the image instead of
transcribing it. The five crops from our own photos are too few to rank
readers (every interval spans 40 points); they only show nothing is broken on
real phone photos. Scoring: `training/compare_readers.py --score-only`
(outputs saved in `training/results/`). Training cost: $1.88.
