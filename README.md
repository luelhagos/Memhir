# Teachify

**Catch the exact line where a student goes off course.**

Teachify watches a student's handwritten math through a camera, stays quiet while
the work is right, and at the first wrong step points at that line and gives a
short hint. The hint never gives the answer; a worked solution, one step at a
time, is shown only when the student asks to do it together. One engine serves
two settings: a phone propped over a notebook at home, and a fixed camera on
every desk at school with a live dashboard for the teacher.

![The student view: the camera frame with the first wrong line boxed and explained, and a zoomed crop of that line](docs/screenshots/home.jpg)

## How it works

1. **Settle detection.** A frame is checked only after the page has changed and
   then held still, so a hand that is still writing never triggers a check.
2. **Step by step judgement.** One Gemini call reads every line and judges each
   one against the line above it. Only the line where a mistake first appears
   is flagged; later lines that follow correctly from it are never spoken about.
3. **SymPy gate.** Where two lines are plain algebra, SymPy checks that the step
   keeps the same solutions. A hint is given only when the model and SymPy
   agree; otherwise the student sees "not sure, take another look" and can
   correct a misread line with one tap.
4. **Hints first.** Hints never give the answer and escalate on repeated
   attempts at the same line: a nudge, a specific pointer, then an offer to
   work through it together. The full solution is shown only in that
   walkthrough, one step at a time, when the student asks. Hints are written in
   English, Spanish or Tigrinya.

## Two deployments

| | Home | Classroom |
|---|---|---|
| Camera | a phone propped over the notebook | a fixed camera above each desk (RTSP) |
| Cues | voice, caption, screen flash, vibration | private to the student: caption, vibration, a desk light; no voice |
| Teacher | none | sees which desks need a visit, the line and the kind of mistake |
| Data kept | the last frame in memory; cached results | desk numbers, never names; transcribed lines and verdicts on disk; frames are not stored |

With `TEACHIFY_UI=1` the classroom layer adds per-desk alerts the teacher works
through, an "I'm stuck" button and a desk light, reteach banners when several
desks share a slip, a heatmap by problem and kind of mistake, and lesson exports.

![The teacher dashboard: which desks need a visit and, for each alert, the student's lines, what happened and what to say](docs/screenshots/teacher-dashboard.png)

Deliberately out of scope: giving answers, cheating or attention detection,
and gamification.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo 'GEMINI_API_KEY=your-key' > .env
TEACHIFY_UI=1 uvicorn main:app --reload
```

Open http://127.0.0.1:8000 for the student page and `/teacher` for the class
dashboard. A phone camera needs HTTPS; over USB, run `scripts/phone_link.sh`
and open `http://localhost:8000` on the phone. All pages and endpoints are
listed in [`docs/api.md`](docs/api.md).

## Configuration

Settings are environment variables; a `.env` file is read.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | required | Google AI Studio key |
| `GEMINI_MODEL` | `gemini-3.6-flash` | the model that reads and judges |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | used when the main model refuses or times out |
| `TEACHIFY_UI` | `0` | `1` turns on the classroom layer |
| `ACCESS_TOKEN` | unset | a class code required for model calls and teacher actions |
| `MEMHIR_SOURCE` | `browser` | default camera: `browser` (phone) or `rtsp` (desk camera) |
| `MEMHIR_RTSP_URL` | unset | `rtsp://USER:PASS@CAMERA_IP:554/stream1` |
| `MEMHIR_CROP` | unset | `x,y,w,h` of the sheet in the camera frame (`scripts/pick_crop.py` helps) |
| `MEMHIR_READER_URL` | unset | address of the fine-tuned reader (`training/serve_reader.py`) |

Memhir is the engine's working name; it remains in variable names, code
comments and the model names.

## Results

**Handwriting reader.** We fine-tuned an open 4B vision model with LoRA for
$1.88 and compared it with the hosted models the app can use, on 1,000
held-out HME100K lines (exact match, Wilson 95% intervals).

| Reader | Weights | Exact | 95% CI | CER |
|---|---|---|---|---|
| **Qwen3.5-4B + our LoRA** | open | **76.5%** | [73.8, 79.0] | 0.036 |
| Gemini 3.6 Flash (the app's reader) | closed | 57.9% | [54.8, 60.9] | 0.119 |
| Qwen3.5-4B base | open | 52.0% | [48.9, 55.1] | 0.113 |
| Gemini 3.5 Flash-lite (fallback) | closed | 51.1% | [48.0, 54.2] | 0.171 |
| Claude Sonnet 5.5 | closed | 49.1% | [46.0, 52.2] | 0.662 |

The LoRA learned this dataset's conventions, so the gap is an upper bound. With
more data and a 9B base the reader reaches 80.9% on HME100K and 85.3% on
MathWriting stylus ink, where Gemini 3.6 Flash scores 58.5%. The adapters
from the later rounds are on the Hugging Face Hub:
[`luel/memhir-handwriting-qwen3.5-4b-lora`](https://huggingface.co/luel/memhir-handwriting-qwen3.5-4b-lora)
(4B on all the data, 78.7% on HME100K) and
[`luel/memhir-handwriting-qwen3.5-9b-lora`](https://huggingface.co/luel/memhir-handwriting-qwen3.5-9b-lora).
Data, parameters and costs are in
[`docs/results.md`](docs/results.md); the training code is in
[`training/`](training/README.md).

**Judging.** On 29 labelled pages (`scripts/accuracy_test.py`; the 24
synthetic ones are in `test_images/`, the handwritten photos are not
published), step by step judging leaves every valid line after a mistake
unflagged (18 of 18), where whole-page grading flags all of them.

## Tests

```bash
python scripts/test_verify.py        # the SymPy gate, offline
python scripts/test_page.py          # page behaviour in headless Chrome, model stubbed (needs a running server)
python scripts/test_teacher.py       # the classroom layer end to end (a few Gemini calls)
python scripts/test_rtsp_source.py   # desk-camera mode on a video file, no camera needed
```

## Deploying

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-key --data-file=-
TEACHIFY_UI=1 MAX_INSTANCES=1 scripts/deploy_cloudrun.sh
```

This deploys to Google Cloud Run with the key mounted from Secret Manager.
Class state is in memory, so run one instance. The desk cameras stay on the
classroom's own server.

## Data, models and licence

Handwriting data: HME100K (Yuan et al., 2022) and MathWriting (Gervais et al.,
2024, CC BY-NC-SA 4.0); synthetic lines use Google Fonts handwriting faces
(OFL). Models: Gemini (Google), Qwen3.5-4B and Qwen3.5-9B (Alibaba) fine-tuned
on Tinker (Thinking Machines).

Code is released under the MIT licence (see `LICENSE`). The reader adapters
on the Hugging Face Hub are released under CC BY-NC-SA 4.0, following their
training data.

## Hackathon

Teachify was developed at the Triangle AI Hackathon 2026. Project page:
[devpost.com/software/teachify](https://devpost.com/software/teachify)
