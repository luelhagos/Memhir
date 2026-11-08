# Memhir

*Your mentor, beside you as you work.* ("Memhir" means teacher.)

A tutor that watches handwritten math through a camera, stays quiet while the
work is right, and at the first wrong step points at that line and gives a
short hint, never the answer. One Gemini call per check reads the page and
judges each step against the line above; SymPy re-checks every algebra step
from the transcribed text, and only an error both agree on is spoken.

**One engine, two deployments.**
*Home*: a phone propped over the notebook (`MEMHIR_SOURCE=browser`, default);
voice hints, captions, flash, vibration; hints in English, Spanish or Tigrinya.
*Classroom*: a fixed camera over each desk (`MEMHIR_SOURCE=rtsp`,
`MEMHIR_RTSP_URL`, `MEMHIR_CROP`); cues private to the student, no voice;
frames stay on the classroom server. No answers given, no cheating detection.

## Run it

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    echo 'GEMINI_API_KEY=...' > .env         # optional: GEMINI_MODEL, GEMINI_FALLBACK_MODEL
    uvicorn main:app --reload                # open http://127.0.0.1:8000

On an Android phone over USB: `scripts/phone_link.sh`, then open
`http://localhost:8000` in Chrome on the phone. Laptop second screen:
`http://127.0.0.1:8000/?screen`.

## Results

Handwriting reader comparison on 1,000 held-out HME100K line crops
(`training/compare_readers.py`; exact match after normalisation, Wilson 95% CI):

| Reader | Exact | 95% CI | CER | Cost for 1,005 lines |
|---|---|---|---|---|
| **Qwen3.5-4B + our LoRA** (open weights) | **76.5%** | [73.8, 79.0] | 0.036 | ~$0.05 |
| Gemini 3.6 Flash (the app's reader) | 57.9% | [54.8, 60.9] | 0.119 | $0.88 |
| Qwen3.5-4B base | 52.0% | [48.9, 55.1] | 0.113 | ~$0.05 |
| Gemini 3.5 Flash-lite (fallback) | 51.1% | [48.0, 54.2] | 0.171 | $0.37 |
| Claude Sonnet 5.5 | 49.1% | [46.0, 52.2] | 0.662 | $0.36 |

The LoRA: Qwen3.5-4B, rank 16, one epoch over 20,016 lines, trained on Tinker
for $1.88 in 2 h 9 min. It was trained on the same dataset's conventions, so the
gap over the hosted models is an upper bound; the direction is not in doubt.
Full write-up, parameters and every cost: [docs/results.md](docs/results.md).

Judging evidence (`scripts/accuracy_test.py`, 29 labelled images): step-by-step
judging leaves every valid line after a mistake unflagged (18/18) where
whole-page grading flags all of them (0/18); the SymPy gate removed the one
false alarm on the synthetic set.

## Tests

    python scripts/test_verify.py          # SymPy gate, offline
    python scripts/test_page.py            # page behaviour in headless Chrome, model stubbed (server running)
    python scripts/test_rtsp_source.py     # classroom camera mode on a video file, no camera needed

## Deploy to Cloud Run (Home mode)

    gcloud services enable run.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com
    printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-key --data-file=-
    scripts/deploy_cloudrun.sh             # prints the service URL

The key lives in Secret Manager only; nothing secret is in the image.
Classroom (RTSP) mode runs on the classroom's own server, not in the cloud.

## Layout

`main.py` (FastAPI) and `static/index.html` (vanilla JS) are the app;
`sources/rtsp_source.py` the desk camera; `training/` the reader fine-tune and
benchmark; `scripts/` tests and helpers; `docs/results.md` the results.
