# Training the handwriting reader (Tinker LoRA)

Goal: a small vision-language model that turns a photo crop of ONE handwritten
math line into plain text (`3x = 10 - 5`), to replace or back up the Gemini
transcription step. The judgement pipeline (verdicts, SymPy gate) stays as it
is; only the "read the line" step changes.

Training runs on Tinker's GPUs. This laptop only prepares data, sends batches
and receives losses, so it can stay CPU-only.

## Docs, in the order you will use them

1. Quickstart (install, API key, first LoRA loop): https://tinker-docs.thinkingmachines.ai/tinker/quickstart/
2. VLM classifier recipe (our starting point): https://tinker-docs.thinkingmachines.ai/cookbook/recipes/vlm-classifier/
3. Vision inputs (ImageChunk + prompt): https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/#vision-inputs
4. Supervised learning guide: https://tinker-docs.thinkingmachines.ai/cookbook/supervised-learning/
5. Sampling from the trained model: https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/#sample-text
6. Checkpoints and downloading LoRA weights: https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/ and https://tinker-docs.thinkingmachines.ai/cookbook/api-reference/weights/download/

## Setup

    cd training
    uv venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, see note below
    pip install tinker tinker-cookbook pillow
    export TINKER_API_KEY=...            # from the Tinker console (billing must be on)

## Data

Two sources, both written as JSONL lines `{"image": "<path>", "text": "<target>"}`:

- **HME100K** (handwritten math expressions with LaTeX labels). Download it
  from the official site, https://ai.100tal.com/dataset (the GitHub page
  github.com/Phymond/HME100K is only a README pointing there), and unpack it
  under `training/data/HME100K/` keeping its own layout: `train/train_images/`
  with `train/train_labels.txt`, and `test/test_images/` with
  `test/test_labels.txt`. The label files are `name<TAB>latex` per line. No
  licence is stated; the authors ask to cite Yuan et al., "Syntax-Aware
  Network for Handwritten Mathematical Expression Recognition" (2022).
  We take a subset (default 5,000 train / 500 test) because this is a LoRA on a
  4B model, not a from-scratch run.
- **Our own line crops**: every labelled handwritten photo in
  `../test_images/` (the `labels.json` files) is sent once to the running
  Memhir server, each labelled line is cropped by the bounding box the model
  returned, and the crop is paired with the *label text*, not the model's
  reading. These are few but they are the real target domain (pen on paper,
  phone camera, shadows).

    python prepare_data.py --hme data/HME100K --train-n 5000 --test-n 500
    # writes data/train.jsonl, data/test.jsonl, data/crops/

Targets: HME100K gives LaTeX; our labels are plain keyboard text. The prompt
asks for "plain keyboard text", so `prepare_data.py` converts the common LaTeX
forms (`\frac{a}{b}` -> `a/b`, `x^{2}` -> `x^2`, `\times` -> `*`, `\sqrt{..}` ->
`sqrt(..)`) and drops HME100K lines that still contain a backslash afterwards.

## Train

    python train_lora.py --model Qwen/Qwen3.5-4B --rank 16 --epochs 1 --lr 1e-4

What changed from the VLM classifier recipe: the model name, the target is free
text instead of a class label, the dataset builder reads our JSONL, and the
renderer is the non-thinking Qwen chat template (`qwen3_5_disable_thinking`).
Everything else is the recipe's supervised loop.

The script saves sampler weights every `--save-every` steps and prints the
`tinker://...` paths. Keep the last one for `eval.py`.

## Evaluate

    python eval.py --model-path tinker://<run_id>/sampler_weights/final --limit 200
    python eval.py --gemini --limit 200          # the same crops through Gemini, for the baseline row

Reports character error rate (CER) and exact-match rate on `data/test.jsonl`,
separately for HME100K crops and for our own crops. The number that matters
for the product is the exact-match rate on our own crops.

## Results (2026-11-07, full 20k run, `tinker://99e96671-…/sampler_weights/final`)

Full write-up (parameters, data, costs): [../docs/results.md](../docs/results.md).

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

Compare several readers in one go (each saves to `results/<reader>.jsonl` and resumes):

    python compare_readers.py --reader base --reader lora:<tinker path> --reader gemini:gemini-3.6-flash --limit 1000
    python compare_readers.py --reader claude:claude-sonnet-5-5 --limit 1000     # needs ANTHROPIC_API_KEY
    python compare_readers.py --score-only                                        # re-score everything saved, with cost lines

## Use the reader in the app

    python serve_reader.py --model-path tinker://99e96671-ed98-565e-8488-4d2552d03191:train:0/sampler_weights/final

serves `POST /read {"image" | "images"}` on :8001; set `MEMHIR_READER_URL=http://127.0.0.1:8001`
in the app's `.env` and restart it. See the main README, "Using the fine-tuned reader in the app".

## Verified against the installed SDK

The scripts are built on `tinker-cookbook`'s own renderer and supervised loop
(the same machinery as the VLM classifier recipe), not hand-rolled chunks. With
the SDK installed (`tinker` 0.39.0, CPU-only torch) a real training example
builds offline from one of our crops: image chunk plus text chunks, loss weight
only on the target tokens. The only step that needs the API key and billing is
the training run itself.

Smoke test first (two steps on eight lines; proves the whole pipeline, trains
nothing useful):

    export TINKER_API_KEY=...
    python train_lora.py --smoke

Note on PyTorch: `tinker-cookbook` depends on torch, which by default installs
the CUDA build (about 3 GB of GPU libraries). On a CPU-only laptop install the
CPU build first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Export the LoRA for local serving later

    python -c "from tinker_cookbook import weights; weights.download(tinker_path='tinker://<run_id>/external_weights/final', output_dir='./adapter')"

(`save_weights_external("final")` must be called in training first; sampler
weights cannot be downloaded.)
