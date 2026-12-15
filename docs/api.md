# Reference: pages, API and repository layout

## Pages

| Page | Purpose |
|---|---|
| `/` | the student: live camera, checks, hints, ask a question, "do it together". `?desk=N` names the desk; `?screen` is a read-only laptop mirror |
| `/teacher` | the class dashboard (classroom layer) |
| `/stage?desk=N` | three panes for a projector: one student's screen, the dashboard, the desk node |
| `/node?desk=N` | the desk light and button |

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /check` `{image, mode, hint_lang, desk, model, reader}` | read and judge one frame; returns lines with verdict, reason, hints, mistake kind, box, confidence |
| `POST /rejudge` `{lines}` | re-judge from corrected text, no photo |
| `POST /ask`, `/solve`, `/practice` | a question about the work; the step-by-step walkthrough; similar questions |
| `GET /source`, `GET /health` | what the server offers; liveness |
| `GET /access` | checks a class code without a model call |
| `GET /warmup` | one tiny model call, so the first real check is not the slow one |
| `GET /frame.jpg` | the newest cropped desk-camera frame (RTSP mode) |
| `POST /state`, `GET /latest` | the phone reports what it said; the laptop mirror reads the last check (`?desk=N`) |
| `POST /clear` | new session: forget the last check |
| `GET /class`, `POST /class/reset` | the plain class view's data (desk status, error heatmap); new lesson |
| `GET /api/class/settings`, `POST /api/class/settings` | the teacher's language and the class model |
| `GET /api/state`, `GET /api/stream` | the class snapshot; the same over server-sent events |
| `POST /api/alert/{id}/ack` · `/resolve` · `/feedback` | the teacher's actions on an alert |
| `GET /api/device/{id}`, `POST /api/device/{id}/press` | the desk light; the desk button or "I'm stuck" |
| `GET /api/export/lesson.csv` · `reteach.csv` · `lesson.json` | the lesson's slip episodes; what to reteach; everything |
| `POST /api/demo/simulate`, `/api/demo/reset` | replay saved pages as extra desks; new lesson |

`/api/*`, `/node` and `/stage` exist only with `TEACHIFY_UI=1`.

## Repository layout

```
main.py                  FastAPI backend: the engine, the classroom layer, the API
static/index.html        the student page (vanilla JS, no build step)
static/teacher.html      the class dashboard
static/class.html        the plain class view, served at /teacher when TEACHIFY_UI is off
static/teachify/         stage and desk-node pages, shared stylesheet
sources/rtsp_source.py   desk camera: newest frame, reconnects, crop
scripts/                 tests, the deploy scripts, the phone link, the class simulator, the crop picker
training/                data preparation, LoRA fine-tune, benchmark, reader sidecar
training/judge/          synthetic step data with planted mistakes, judge fine-tune and scoring
docs/results.md          the reader results with every parameter and cost
docs/screenshots/        the pictures used in the README
test_images/             the labelled typed and synthetic test sets
```
