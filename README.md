# Teachify

**Catch the exact line where a student goes off course.**

Teachify watches a student's handwritten math through a camera, stays quiet while
the work is right, and at the first wrong step points at that line and gives a
short hint. It never gives the answer. One engine serves two settings: a phone
propped over a notebook at home, and a fixed camera on every desk at school
with a live dashboard for the teacher.

## Contents

1. [How it works](#how-it-works)
2. [Two deployments](#two-deployments)
3. [Quick start](#quick-start)
4. [Configuration](#configuration)
5. [Pages and API](#pages-and-api)
6. [Results](#results)
7. [Training the handwriting reader](#training-the-handwriting-reader)
8. [Tests](#tests)
9. [Deploying](#deploying)
10. [Repository layout](#repository-layout)
11. [Data, models and licence](#data-models-and-licence)

## How it works

```
camera frame -> settle detection -> Gemini reads and judges -> SymPy second opinion -> policy -> cues
(phone or       (the pen has        every line, each against    re-derives each step     (hint,     (voice, caption,
 desk camera)    lifted)             the line above; two hints   from the text; agree     escalate,  buzz, flash,
                                     and a box per line          or disagree              cool-down)  desk light)
```

- **Settle detection.** The page compares a small greyscale copy of the frame
  every second with the previous one and with the last-checked frame. A check
  is sent only when the page has changed and then held still, so a hand that is
  still writing never triggers one.
- **Step-conditional judgement.** One model call reads every line and judges
  each one only against the line directly above it. Only the line where a
  mistake first appears is flagged; later lines that follow correctly from it
  are marked *consistent* and never spoken about. The prompt transcribes first
  and judges second, and is told never to correct while transcribing.
- **Neuro-symbolic gate.** Where two consecutive lines are plain algebra, SymPy
  solves both and checks that the step preserves the solution set (with
  variable bindings, numeric substitution, crossed-out lines, restarts and
  operation annotations such as `-7  -7` handled). The verdict is spoken only
  when the model and SymPy agree; a disagreement becomes "not sure, take another
  look"; a misread line can be corrected by the student with one tap and is
  re-judged from the corrected text.
- **Hints, never answers.** Hints escalate on repeated attempts at the same line
  (a nudge, then a specific pointer, then an offer to work it through together).
  The full solution is shown only after two hints or on request, one step at a
  time. Hints are produced in the student's language (English, Spanish,
  Tigrinya).

## Two deployments

| | Home: personal tutor | Classroom: a camera on every desk |
|---|---|---|
| Camera | the phone, propped over the notebook | a fixed camera above each desk (RTSP), pen and paper unchanged |
| Cues | voice hint, caption, screen flash, vibration | private to the student: caption, vibration, a desk light; no voice |
| Who sees what | the student | the student sees their cue; the teacher sees which desks need a visit, the line, the kind of mistake, and after class where the whole class slipped |
| Identity | none | desk numbers, never names |
| Data kept | the last frame, in memory, for the laptop mirror; results cached for reliability | the last frame is held in memory for the laptop mirror; only transcribed lines and verdicts are written to disk; frames go to the model for the check and are not stored |

The classroom layer (`TEACHIFY_UI=1`) adds, on top of the same engine: per-desk
alerts the teacher works through (open, then "On my way", then resolved, with a
Helpful / Off-target rating), a student "I'm stuck" button and a desk light,
"N desks have the same issue" reteach banners, a heatmap of confirmed errors by
problem and kind of mistake, time to fix, and lesson exports. An alert closes
itself when the desk's next check no longer shows the slip.

The engine was developed under the working name Memhir, which still appears
in environment variable names (`MEMHIR_*`) and the repository layout.

Deliberately out of scope: giving answers, cheating or attention detection,
and gamification (points, streaks, timers on students).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo 'GEMINI_API_KEY=your-key' > .env
TEACHIFY_UI=1 uvicorn main:app --reload
```

Open http://127.0.0.1:8000 on the laptop, or on a phone. A phone needs a
secure context for its camera: either the deployed HTTPS URL, or over USB with
`scripts/phone_link.sh` and `http://localhost:8000` on the phone.

For a desk camera, add `MEMHIR_RTSP_URL` and `MEMHIR_CROP` (below); the phone
then offers *Camera: Phone / Desk*.

## Configuration

All settings are environment variables (a `.env` file is read).

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | required | Google AI Studio key |
| `GEMINI_MODEL` | `gemini-3.6-flash` | the model that reads and judges |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | tried when the main model refuses or times out |
| `TEACHIFY_UI` | `0` | `1` turns on the classroom layer: dashboard, alerts, desk lights, exports, `/api/*` |
| `ACCESS_TOKEN` | unset | a class code; when set, every call that spends model credits and every teacher action needs it (`?token=` in the page URL, or typed into the page) |
| `MEMHIR_SOURCE` | `browser` | default camera: `browser` (phone) or `rtsp` (desk camera) |
| `MEMHIR_RTSP_URL` | unset | `rtsp://USER:PASS@CAMERA_IP:554/stream1`; when set, the page offers the camera switch |
| `MEMHIR_CROP` | unset | `x,y,w,h` in pixels of the camera frame: the sheet of paper (`scripts/pick_crop.py` helps) |
| `MEMHIR_READER_URL` | unset | the fine-tuned handwriting reader's sidecar (`training/serve_reader.py`, or `scripts/deploy_reader.sh` on Cloud Run); when set, every check can be re-read by the custom Qwen3.5-4B reader |

## Pages and API

| Page | Purpose |
|---|---|
| `/` | the student: live camera, checks, hints, ask a question, "do it together". `?desk=N` names the desk; `?screen` is a read-only laptop mirror |
| `/teacher` | the class dashboard (classroom layer) |
| `/stage?desk=N` | three panes for a projector: one student's screen, the dashboard, the desk node |
| `/node?desk=N` | the desk light and button |

| Endpoint | Purpose |
|---|---|
| `POST /check` `{image, mode, hint_lang, desk, model, reader}` | read and judge one frame; returns lines with verdict, reason, hints, mistake kind, box, confidence |
| `POST /rejudge` `{lines}` | re-judge from corrected text, no photo |
| `POST /ask`, `/solve`, `/practice` | a question about the work; the step-by-step walkthrough; similar questions |
| `GET /source`, `GET /health` | what the server offers; liveness |
| `GET /api/state`, `GET /api/stream` | the class snapshot; the same over server-sent events |
| `POST /api/alert/{id}/ack` · `/resolve` · `/feedback` | the teacher's actions on an alert |
| `GET /api/device/{id}`, `POST /api/device/{id}/press` | the desk light; the desk button or "I'm stuck" |
| `GET /api/export/lesson.csv` · `reteach.csv` · `lesson.json` | the lesson's slip episodes; what to reteach; everything |
| `POST /api/demo/simulate`, `/api/demo/reset` | replay saved pages as extra desks; new lesson |

`/api/*`, `/node` and `/stage` exist only with `TEACHIFY_UI=1`.

## Results

**Handwriting reader.** We fine-tuned an open 4B vision model to transcribe
handwritten math lines and compared it with the hosted models the app can use,
on 1,000 held-out HME100K line crops (exact match after normalisation; Wilson
95% intervals; full write-up with data, parameters and costs in
[`docs/results.md`](docs/results.md)).

| Reader | Weights | Exact | 95% CI | CER | Cost, 1,005 lines |
|---|---|---|---|---|---|
| **Qwen3.5-4B + our LoRA** | open | **76.5%** | [73.8, 79.0] | 0.036 | ~$0.05 |
| Gemini 3.6 Flash (the app's reader) | closed | 57.9% | [54.8, 60.9] | 0.119 | $0.88 |
| Qwen3.5-4B base | open | 52.0% | [48.9, 55.1] | 0.113 | ~$0.05 |
| Gemini 3.5 Flash-lite (fallback) | closed | 51.1% | [48.0, 54.2] | 0.171 | $0.37 |
| Claude Sonnet 5.5 | closed | 49.1% | [46.0, 52.2] | 0.662 | $0.36 |

The LoRA (rank 16, one epoch over 20,016 lines) cost $1.88 and 2 h 9 min on
Tinker. It was trained on the same dataset's conventions, so the gap over the
hosted models is an upper bound. A second round on 36,000 further lines (new
HME100K ids, Google's MathWriting, synthetic lines in 28 handwriting fonts)
reached 78.3% on HME100K, **79.6% on MathWriting** (held-out stylus ink, where
Gemini 3.6 Flash scores 58.5% and round 1 only 49.2%) and 98.8% on the
synthetic set (Gemini 88.8%). A third round over the remaining 49,000 lines
reached 78.7%, **83.0%** and 99.2%. The same recipe on Qwen3.5-9B over all
105,000 lines reached 80.9%, **85.3%** and 99.6% for $19.44. The adapters are
on the Hugging Face Hub as `luel/memhir-handwriting-qwen3.5-4b-lora` and
`luel/memhir-handwriting-qwen3.5-9b-lora`. Details, every parameter and cost:
`docs/results.md`.

**Judging.** On 29 labelled images (`scripts/accuracy_test.py`), step-by-step
judging leaves every valid line after a mistake unflagged (18/18) where
whole-page grading flags all of them (0/18), and the SymPy gate removed the one
false alarm on the synthetic set.

## Training the handwriting reader

`training/` holds the data preparation (HME100K, MathWriting, a synthetic
generator), the LoRA fine-tune on [Tinker](https://thinkingmachines.ai/tinker/),
the multi-reader benchmark, and a small sidecar that serves the fine-tuned
reader to the app. See [`training/README.md`](training/README.md).

## Tests

```bash
python scripts/test_verify.py        # the SymPy gate, offline (39 step pairs, 13 whole pages)
python scripts/test_page.py          # page behaviour in headless Chrome with the model stubbed (needs a running server)
python scripts/test_teacher.py       # the classroom layer end to end on a spare port
python scripts/test_rtsp_source.py   # desk-camera mode on a video file, no camera needed
```

## Deploying

The Home product and the classroom dashboard run on Google Cloud Run; the desk
camera itself stays on the classroom's own server.

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com
printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-key --data-file=-
TEACHIFY_UI=1 SERVICE=memhir-demo REGION=us-central1 MAX_INSTANCES=1 scripts/deploy_cloudrun.sh
```

The key is mounted from Secret Manager; nothing secret is in the image. Class
state is in memory, so run one instance.

## Repository layout

```
main.py                  FastAPI backend: the engine, the classroom layer, the API
static/index.html        the student page (vanilla JS, no build step)
static/teacher.html      the class dashboard
static/class.html        the plain class view, served at /teacher when TEACHIFY_UI is off
static/teachify/         stage and desk-node pages, shared stylesheet
sources/rtsp_source.py   desk camera: newest frame, reconnects, crop
scripts/                 tests, the deploy script, the phone link, the class simulator, the crop picker
training/                data preparation, LoRA fine-tune, benchmark, reader sidecar
training/judge/          synthetic step data with planted mistakes, judge fine-tune and scoring
docs/results.md          the reader results with every parameter and cost
test_images/             the labelled typed and synthetic test sets
```

## Data, models and licence

Handwriting data: HME100K (Yuan et al., 2022) and MathWriting (Gervais et al.,
2024, CC BY-NC-SA 4.0); synthetic lines use Google Fonts handwriting faces
(OFL). Models: Gemini (Google), Qwen3.5-4B and Qwen3.5-9B (Alibaba) fine-tuned
on Tinker (Thinking Machines).

Code is released under the MIT licence (see `LICENSE`).
