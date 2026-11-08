"""Study Companion backend.

/check    - the core: read the page, judge each line, hint, locate (one model call)
/ask      - the student asks a question about their work
/solve    - "let's do it together": a worked solution, one step at a time
/practice - three similar questions to try next
"""

import base64
import copy
import hashlib
import io
import json
import os
import re
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import sympy
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from google import genai
from google.genai import types
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, rationalize, standard_transformations)

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")
MAX_SIDE = 1600  # px; longer photos are downscaled before sending
THINKING_BUDGET = 1024  # tokens; 0 = fastest, higher = more careful judging
TIMEOUT_MS = 10_000  # per model; give up on a slow model and try the fallback sooner
VERDICTS = {"correct", "consistent", "error", "unclear"}
MISTAKES = ["none", "sign", "arithmetic", "distribution", "dropped term",
            "one side only", "exponent", "fraction", "copying", "other"]
INDEX_HTML = Path(__file__).parent / "static" / "index.html"

# ---------------------------------------------------------------- prompts

CHECK_PROMPT = """
You are a patient math tutor looking at a photo of a student's handwritten work.

Work in two passes. FIRST transcribe every line character for character,
keeping every coefficient, sign, exponent and term exactly as written, even
when it is wrong; never tidy or correct a line while transcribing. ONLY THEN
judge each transcribed line against the transcribed line above it.

Return one entry per line, top to bottom:

- "index": 0 for the top line, counting down the page.
- "text": the transcription, as plain text a keyboard can type
  (e.g. "2x + 4 = 10" or "∫ x^2 dx = x^3/3 + C"). No LaTeX and no backslashes:
  write fractions with "/", powers with "^", and symbols like ∫ π √ directly.
- "reason": one short sentence (15 words or fewer) explaining the verdict.
  For "error": it is shown on screen, so it must not reveal the correct value.
  For "consistent": say what you expected and what you read, for example
  "From 2x = 8 + 3 I expect 2x = 11; this follows from line 2's slip."
- "verdict":
    "correct"    - the line follows validly from the line directly above it,
                   and no earlier line was an error. The first line is the
                   problem statement: "correct" if readable.
    "consistent" - the line follows validly from the line directly above it,
                   but an earlier line was an error that it carries forward.
    "error"      - the line does not follow from the line directly above it.
    "unclear"    - you cannot read it confidently or cannot tell what was meant.
- "hint": for "error", one short sentence a tutor would say out loud as a
  gentle first nudge. Point at the KIND of mistake and where to look. Never
  state the correct value, the corrected line, or the final answer. For
  "unclear", ask the student to rewrite the line more clearly. Otherwise "".
- "hint2": for "error", a second, more specific spoken hint for a student who
  is still stuck after the first: name the exact term or operation to redo
  (e.g. "When the 6 crosses the equals sign, what happens to its sign?").
  Still never the correct value or the corrected line. Otherwise "".
- "mistake": for "error", the category of the mistake: "sign", "arithmetic",
  "distribution", "dropped term", "one side only", "exponent", "fraction",
  "copying" or "other". For every other line, "none".
- "bbox": [ymin, xmin, ymax, xmax] drawn tightly around that line, each value
  on a 0-1000 scale relative to the image height and width.

Rules:
- Judge each line only against the line directly above it, using your
  transcription of both. If an earlier line is wrong but this line follows
  correctly from it, this line is "consistent", never "error". A mistake is
  flagged only on the line where it first appears.
- Be conservative. If the handwriting is messy or ambiguous, use "unclear"
  rather than guessing. Never mark "error" unless you are sure what is written.
- A line that substitutes some values but leaves other symbols unsubstituted
  (e.g. "x = (-4 + sqrt(16 - 4(4))) / (2a)" after "a = 2, b = 4, c = 2") is NOT
  an error if it is equivalent under the stated values. Only flag a
  substitution error if a substituted value is wrong.
- If a line starts a new problem on the same page, mark it "correct" and begin
  its "reason" with "New problem:".
- Only mark "correct" when you have actually checked the step (or it clearly
  starts a new problem). A line you cannot verify, or that does not connect to
  the work around it, is "unclear" - never "correct".
- The student may still be writing. If the last line looks unfinished (for
  example it ends with "=" or an operator), or a hand or pen covers part of a
  line, mark that line "unclear", not "error".
- A line that is crossed out or scribbled over is withdrawn. Still judge it as
  written (its verdict as if it were live), but start its "reason" with
  "Crossed out:" and give no hint. Judge the next line against the nearest line
  above that is not crossed out. If a crossed-out line cannot be read at all,
  use "unclear" with the reason "Crossed out: unreadable".
- "summary": one short, encouraging sentence for the student. No answers.
- If there is no handwritten math in the photo, return "lines": [] and say so
  in "summary".

Return strict JSON only.
"""

REJUDGE_PROMPT = """
You are a patient math tutor. The student has confirmed the exact text of
every line of their work (below, top to bottom, one per line). Do not change
any line. Judge each line against the line directly above it with the same
rules as before: "correct", "consistent" (follows from the line above but
carries an earlier error forward), "error" (first appearance of a mistake) or
"unclear". Return the same fields as a photo check, with "text" copied exactly
and "bbox" as [0, 0, 0, 0]. "summary": one short encouraging sentence.

Return strict JSON only.
"""

# Baseline for the accuracy test only: grade the whole page against the right
# answer, with no "relative to the line above" conditioning.
GLOBAL_PROMPT = """
You are a math teacher grading a photo of a student's handwritten solution.

First solve the problem yourself to get the correct final answer and the
correct intermediate values. Then read the handwritten lines top to bottom and
return one entry per line with the same fields as below:

- "index", "text" (plain keyboard text, transcribed exactly, no LaTeX),
  "reason" (one short sentence), "bbox" ([ymin, xmin, ymax, xmax], 0-1000).
- "verdict": "correct" if the line is a true statement consistent with the
  correct solution; "error" if it is false or inconsistent with the correct
  solution (a line that carries an earlier mistake forward is also "error");
  "unclear" if you cannot read it.
- "hint": for "error", one short spoken sentence that does not give the
  answer; otherwise "". "hint2": "". "mistake": the category for "error"
  ("sign", "arithmetic", "distribution", "dropped term", "one side only",
  "exponent", "fraction", "copying", "other"), else "none".
- "summary": one short sentence.

Return strict JSON only.
"""

ASK_PROMPT = """
You are a patient, friendly math tutor sitting beside a student. You can see
their handwritten page in the photo (if one is attached). They have just asked
you a question out loud.

Answer in 1 to 3 short sentences that sound natural when spoken. Plain words
only: no LaTeX, no markdown, no bullet points.

You are a tutor, not a solver:
- Never give the final answer or write the corrected line for them.
- Explain the idea, point at where to look, or ask a guiding question.
- If they ask you to just show the solution, say they can tap
  "Let's do it together" and you will work through it with them step by step.
- If the question is not about their studies, answer briefly and kindly steer
  back to the work.

Return strict JSON only: {"answer": "..."}.
"""

SOLVE_PROMPT = """
You are a patient math tutor. The student got stuck, so you are now working
the problem through together with them, one step at a time, from the start.

Return the full worked solution as 3 to 8 steps:
- "write": the line you would write on the page for this step, as plain
  keyboard text (e.g. "2x = 10 - 6"). No LaTeX, no backslashes.
- "say": one short, friendly sentence you would say out loud while writing it,
  explaining why. If the student's own work went wrong at this step, mention
  it kindly (e.g. "This is where the sign flipped in your version.").
The last step must reach the final answer. Also return "answer": the final
answer on its own (e.g. "x = 2").

Return strict JSON only.
"""

PRACTICE_PROMPT = """
You are a math tutor. Write exactly three practice problems similar to the
problem the student was solving: the same type and difficulty, with different
numbers. The problem is the equation the work starts from, never the final
answer line (if the work only shows "x = -2", work out from the lines what kind
of problem led there, and write problems of that kind). If a mistake type is
given, make sure the problems give practice at exactly that.
Plain keyboard text only (e.g. "3x + 7 = 19"), no LaTeX, and no answers.

Return strict JSON only: {"problems": ["...", "...", "..."]}.
"""

# ---------------------------------------------------------------- schemas

STRING = {"type": "STRING"}

LINE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "index": {"type": "INTEGER"},
        "text": STRING,
        "reason": STRING,
        "verdict": {"type": "STRING", "enum": sorted(VERDICTS)},
        "hint": STRING,
        "hint2": STRING,
        "mistake": {"type": "STRING", "enum": MISTAKES},
        "bbox": {"type": "ARRAY", "items": {"type": "INTEGER"}},
    },
    "required": ["index", "text", "reason", "verdict", "hint", "hint2", "mistake", "bbox"],
    # Transcribe and reason first, then decide: better verdicts.
    "propertyOrdering": ["index", "text", "reason", "verdict", "hint", "hint2", "mistake", "bbox"],
}

CHECK_SCHEMA = {
    "type": "OBJECT",
    "properties": {"lines": {"type": "ARRAY", "items": LINE_SCHEMA}, "summary": STRING},
    "required": ["lines", "summary"],
    "propertyOrdering": ["lines", "summary"],
}

ASK_SCHEMA = {"type": "OBJECT", "properties": {"answer": STRING}, "required": ["answer"]}
ASK_LOCAL_SCHEMA = {"type": "OBJECT", "properties": {"answer": STRING, "answer_local": STRING},
                    "required": ["answer", "answer_local"], "propertyOrdering": ["answer", "answer_local"]}
ASK_LANG_NOTES = {
    "es": 'Also fill "answer_local": the same answer in Spanish. Keep math expressions unchanged.',
    "ti": 'Also fill "answer_local": the same answer in Tigrinya (Ge\'ez script). Keep math expressions unchanged.',
}

STEP_SCHEMA = {
    "type": "OBJECT",
    "properties": {"write": STRING, "say": STRING},
    "required": ["write", "say"],
    "propertyOrdering": ["write", "say"],
}

SOLVE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"steps": {"type": "ARRAY", "items": STEP_SCHEMA}, "answer": STRING},
    "required": ["steps", "answer"],
    "propertyOrdering": ["steps", "answer"],
}

PRACTICE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"problems": {"type": "ARRAY", "items": STRING}},
    "required": ["problems"],
}

# ---------------------------------------------------------------- hint language
# Only the student-facing hint text changes with the language. The judgement
# (verdicts, indices, transcriptions, reasons) stays in English, so SymPy and
# the English path are untouched. For "en" the prompt and schema are exactly
# the originals.

HINT_LANG_NOTES = {
    "ti": "\n".join(["", 'Also fill "hint_ti" and "hint2_ti": the same two hints written to the student',
                     "in Tigrinya (Ge'ez script). Keep math expressions unchanged. Do not reveal the",
                     'answer. Leave them "" for lines that have no hint.', ""]),
    "es": "\n".join(["", 'Also fill "hint_es" and "hint2_es": the same two hints written to the student',
                     "in Spanish. Keep math expressions unchanged. Do not reveal the answer.",
                     'Leave them "" for lines that have no hint.', ""]),
}


def prompt_for(prompt: str, hint_lang: str) -> str:
    return prompt + HINT_LANG_NOTES.get(hint_lang, "")


def schema_for(hint_lang: str) -> dict:
    """The check schema, plus the extra hint fields when a second language is wanted."""
    if hint_lang not in HINT_LANG_NOTES:
        return CHECK_SCHEMA
    schema = copy.deepcopy(CHECK_SCHEMA)
    line = schema["properties"]["lines"]["items"]
    for field in (f"hint_{hint_lang}", f"hint2_{hint_lang}"):
        line["properties"][field] = STRING
        line["required"].append(field)
        line["propertyOrdering"].append(field)
    return schema


def local_hints(line: dict, raw: dict, hint_lang: str) -> None:
    """Attach the student-language hints; fall back to English silently if missing."""
    if hint_lang not in HINT_LANG_NOTES:
        return
    for field in ("hint", "hint2"):
        text = str(raw.get(f"{field}_{hint_lang}", "") or "").strip()
        if line[field] and not text:
            print(f"{hint_lang} {field} missing for line {line['index'] + 1}; using English")
        line[f"{field}_{hint_lang}"] = text if line[field] else ""

# ---------------------------------------------------------------- requests

# ---------------------------------------------------------------- second reader (optional)
# MEMHIR_READER_URL points at training/serve_reader.py (the fine-tuned handwriting
# reader). When set, every /check becomes two-stage: Gemini reads and judges as
# usual (and gives the line boxes); the reader re-reads each box; where it reads a
# line differently, the lines are re-judged from the reader's text. Off by default.

READER_URL = os.environ.get("MEMHIR_READER_URL", "").strip().rstrip("/")
READER_TIMEOUT_S = 20


def squash_text(text: str) -> str:
    return "".join(text.translate(str.maketrans({"²": "^2", "³": "^3", "×": "*", "−": "-", "·": "*"})).split()).lower()


def line_crops(jpeg: bytes, lines: list[dict]) -> list[bytes | None]:
    """One JPEG per line from its bbox ([ymin, xmin, ymax, xmax], 0-1000), or None when there is no box."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(jpeg))).convert("RGB")
    w, h = img.size
    pad_x, pad_y = int(0.03 * w), int(0.02 * h)
    crops = []
    for line in lines:
        ymin, xmin, ymax, xmax = line.get("bbox") or [0, 0, 0, 0]
        if ymax <= ymin or xmax <= xmin:
            crops.append(None)
            continue
        box = (max(0, xmin * w // 1000 - pad_x), max(0, ymin * h // 1000 - pad_y), min(w, xmax * w // 1000 + pad_x), min(h, ymax * h // 1000 + pad_y))
        buf = io.BytesIO()
        img.crop(box).save(buf, format="JPEG", quality=92)
        crops.append(buf.getvalue())
    return crops


def read_with_sidecar(crops: list[bytes | None]) -> list[str | None]:
    import urllib.request
    todo = [c for c in crops if c]
    if not todo:
        return [None] * len(crops)
    body = json.dumps({"images": [base64.b64encode(c).decode() for c in todo]}).encode()
    request = urllib.request.Request(READER_URL + "/read", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=READER_TIMEOUT_S) as response:
        texts = iter(json.load(response)["texts"])
    return [next(texts) if c else None for c in crops]


def second_reading(jpeg: bytes, result: dict, hint_lang: str) -> dict:
    """Re-read every line with the sidecar; re-judge from its text where it differs. Never raises."""
    lines = result.get("lines") or []
    if not READER_URL or not lines:
        return result
    started = time.perf_counter()
    try:
        texts = read_with_sidecar(line_crops(jpeg, lines))
    except Exception as exc:
        print(f"second reader unavailable ({exc}); keeping the model's reading")
        result["reader"] = {"status": "unavailable", "detail": str(exc)[:120]}
        return result
    changed = [i for i, (line, text) in enumerate(zip(lines, texts)) if text and squash_text(text) != squash_text(line["text"])]
    for line, text in zip(lines, texts):
        line["model_text"] = line["text"]
        if text:
            line["reader_text"] = text
    info = {"status": "ok", "lines_reread": sum(1 for t in texts if t), "lines_changed": len(changed)}
    if changed:
        new_texts = [t if t else line["text"] for line, t in zip(lines, texts)]
        work = "\n".join(f"Line {i + 1}: {text}" for i, text in enumerate(new_texts))
        rejudged = clean_result(generate_with_fallback([prompt_for(REJUDGE_PROMPT, hint_lang), work], schema_for(hint_lang)), hint_lang=hint_lang)
        if len(rejudged["lines"]) == len(lines):
            for i, (old, new, text) in enumerate(zip(lines, rejudged["lines"], new_texts)):
                new["bbox"], new["model_text"], new["reader_text"] = old["bbox"], old["model_text"], old.get("reader_text", "")
                new["text"] = text
                new["read_by"] = "reader" if i in changed else "model"
            result["lines"] = rejudged["lines"]
            result["summary"] = rejudged.get("summary", result.get("summary", ""))
            info["rejudged"] = True
    result["reader"] = dict(info, ms=round((time.perf_counter() - started) * 1000))
    return result


# ---------------------------------------------------------------- frame source
# Two cameras: the phone's (frames posted by the page) and, when MEMHIR_RTSP_URL is
# set, a desk camera whose newest frame the server serves at /frame.jpg. The page
# offers a Phone / Desk switch; MEMHIR_SOURCE=browser|rtsp only picks the default.
# The judging loop is the same whichever camera the frame came from.

FRAME_SOURCE = os.environ.get("MEMHIR_SOURCE", "browser").strip().lower() or "browser"
FRAME_MAX_SIDE = 1600   # /frame.jpg is downscaled to this, like the page does before upload
camera = None   # sources.rtsp_source.RtspSource when a desk camera is configured


def start_frame_source():
    global camera
    url = os.environ.get("MEMHIR_RTSP_URL", "").strip()
    if not url:
        if FRAME_SOURCE == "rtsp":
            raise RuntimeError("MEMHIR_SOURCE=rtsp needs MEMHIR_RTSP_URL (rtsp://user:pass@camera-ip:554/stream1)")
        return None
    from sources.rtsp_source import RtspSource, parse_crop
    camera = RtspSource(url, crop=parse_crop(os.environ.get("MEMHIR_CROP"))).start()
    print(f"desk camera: {camera._safe_url()} crop={camera.crop} (default source: {FRAME_SOURCE})")
    return camera


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_frame_source()
    yield
    if camera:
        camera.stop()


app = FastAPI(title="Study Companion", lifespan=lifespan)


class CheckRequest(BaseModel):
    image: str  # base64 JPEG (a "data:...;base64," prefix is tolerated)
    mode: str = "step"  # "step" (the product) or "global" (baseline for the accuracy test)
    hint_lang: str = "en"  # "en" or "ti": the language of the student-facing hint text only


class AskRequest(BaseModel):
    question: str
    lang: str = "en"         # "en", "es" or "ti": the answer is in English plus, for es/ti, "answer_local"
    image: str = ""          # current camera frame, if there is one
    lines: list[dict] = []   # the last /check result's lines, for context
    history: list[dict] = [] # earlier turns: {"role": "student" | "tutor", "text": "..."}


class RejudgeRequest(BaseModel):
    lines: list[str]         # every line's text, top to bottom, as confirmed by the student
    hint_lang: str = "en"


class SolveRequest(BaseModel):
    problem: str             # the first line of the student's work
    work: list[str] = []     # every line the student wrote, top to bottom


class PracticeRequest(BaseModel):
    problem: str
    work: list[str] = []     # every line the student wrote, so the problem can be told from the answer
    mistake: str = ""        # e.g. "sign"; steers the new problems


class StateUpdate(BaseModel):
    """What the phone is showing or saying, for the laptop screen."""
    said: str | None = None
    steps: list[dict] | None = None
    session: str | None = None


# Demo insurance: the last good result for each exact image (same bytes, mode
# and language), kept in memory and on disk. If every model is refusing
# requests, a photo that was checked before gets its saved result instead of a
# failure. Live camera frames never repeat byte for byte, so they never hit it.
CACHE_DIR = Path(__file__).parent / "cache"
result_cache: dict[str, dict] = {}


def cache_key(jpeg: bytes, mode: str, hint_lang: str) -> str:
    return hashlib.sha256(jpeg + f"|{mode}|{hint_lang}".encode()).hexdigest()


def remember_result(key: str, result: dict) -> None:
    result_cache[key] = result
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(json.dumps(result))
    except OSError as exc:
        print(f"could not write the result cache: {exc}")


def recall_result(key: str) -> dict | None:
    if key in result_cache:
        return result_cache[key]
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        result_cache[key] = json.loads(path.read_text())
        return result_cache[key]
    return None


# The last check, kept in memory for the laptop "second screen" (GET /latest).
latest: dict = {"at": 0.0, "image": "", "result": None, "state": {}}

# ---------------------------------------------------------------- Gemini


@lru_cache
def get_client() -> genai.Client:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(500, "GEMINI_API_KEY is not set (put it in .env)")
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))


def decode_image(b64: str) -> bytes:
    """Base64 image -> upright, downscaled JPEG bytes."""
    try:
        raw = base64.b64decode(b64.split(",", 1)[-1])
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, "image must be a base64-encoded JPEG or PNG") from exc
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=85)
    return out.getvalue()


def image_part(b64: str) -> types.Part:
    return types.Part.from_bytes(data=decode_image(b64), mime_type="image/jpeg")


def generate(client: genai.Client, model: str, parts: list, schema: dict) -> dict:
    """One Gemini call that returns JSON matching `schema`."""
    response = client.models.generate_content(
        model=model,
        contents=parts,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0,
            thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET),
        ),
    )
    return json.loads(response.text)


def generate_with_fallback(parts: list, schema: dict) -> dict:
    """Try MODEL (twice if it was refused quickly, as on an overload spike),
    then FALLBACK_MODEL; 502 if all fail (overload, timeout, bad JSON)."""
    client = get_client()
    attempts = [MODEL, MODEL, FALLBACK_MODEL]
    while attempts:
        model = attempts.pop(0)
        started = time.perf_counter()
        try:
            return generate(client, model, parts, schema) | {"model": model}
        except Exception as exc:
            print(f"{model} failed ({exc})")
            error = exc
            if time.perf_counter() - started > 5 and attempts and attempts[0] == model:
                attempts.pop(0)   # it timed out rather than being refused: do not wait for it again
    raise HTTPException(502, f"Gemini call failed: {error}")

# ---------------------------------------------------------------- /check helpers


def clean_bbox(bbox) -> list[int]:
    """Force [ymin, xmin, ymax, xmax] ints inside 0-1000."""
    if not isinstance(bbox, list) or len(bbox) != 4:
        return [0, 0, 0, 0]
    return [max(0, min(1000, int(v))) for v in bbox]


def clean_line(index: int, line: dict) -> dict:
    """Make one line match the API contract exactly."""
    verdict = line.get("verdict") if line.get("verdict") in VERDICTS else "unclear"
    is_error = verdict == "error"
    return {
        "index": index,
        "text": str(line.get("text", "")),
        "verdict": verdict,
        "reason": str(line.get("reason", "")),
        "hint": str(line.get("hint", "")),
        "hint2": str(line.get("hint2", "")) if is_error else "",
        "mistake": str(line.get("mistake", "other")) if is_error else "none",
        "bbox": clean_bbox(line.get("bbox")),
        "superseded": False,   # set when a later line restarts correctly from before this mistake
        "crossed_out": str(line.get("reason", "")).strip().lower().startswith("crossed out"),
        "new_problem": index > 0 and str(line.get("reason", "")).strip().lower().startswith("new problem"),
    }


def mark_consistent(lines: list[dict]) -> None:
    """After the first error, a valid step is "consistent", never "correct": the
    mistake is flagged once, where it starts, and never spoken about again."""
    first = None
    for line in lines:
        if line["new_problem"]:
            first = None   # a fresh problem: nothing carries forward
        elif line["verdict"] == "error" and not line["crossed_out"] and first is None:
            first = line["index"]
        elif first is not None and line["verdict"] == "correct" and not line["crossed_out"]:
            line["verdict"] = "consistent"
            line["reason"] = f"Follows from line {line['index']} as written; the slip was on line {first + 1}."


def clean_result(result: dict, second_opinion_on: bool = True, hint_lang: str = "en") -> dict:
    lines = [clean_line(i, line) for i, line in enumerate(result.get("lines", []))]
    for line, raw in zip(lines, result.get("lines", [])):
        line["model_verdict"] = line["verdict"]   # the model's own call, before any rule or second opinion
        local_hints(line, raw, hint_lang)
    if second_opinion_on:
        mark_consistent(lines)
        second_opinion(lines)
    return {"lines": lines, "summary": str(result.get("summary", "")), "model": result.get("model", "")}

# ---------------------------------------------------------------- second opinion (SymPy)
# The model reads the handwriting and judges each step. Where two consecutive
# lines are plain algebra, SymPy checks the step exactly and the two are combined:
#   they agree              -> keep the verdict, confidence "high"
#   they disagree           -> "unclear" with a softer message
#   SymPy cannot check it   -> keep the model's verdict, confidence "low"

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor, rationalize)
SAFE_LINE = re.compile(r"^[0-9a-zA-Z+\-*/^=(). ]{1,80}$")   # plain algebra only; nothing eval could abuse
KNOWN_NAMES = {"sqrt", "sin", "cos", "tan", "log", "ln", "exp", "pi"}
SWAPS = {"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-", "²": "^2", "³": "^3", "π": "pi", "√": "sqrt "}
HUGE_POWER = re.compile(r"\^[^+\-=]*\^|\^\s*\(?\s*\d{3,}")   # power towers and 3+ digit exponents
SOFT_REASON = "I'm not sure about this step - worth a second look."
SOFT_HINT = "I'm not certain about this line. Could you check it once more?"


def parse_side(text: str):
    """One side of an equation -> SymPy expression, or None."""
    try:
        expr = parse_expr(text, transformations=TRANSFORMS, local_dict={"ln": sympy.log})
    except Exception:
        return None
    return expr if isinstance(expr, sympy.Expr) else None


def parse_line(text: str):
    """A transcribed line -> ("equation", lhs - rhs) or ("expression", expr); None if it is not plain algebra."""
    for old, new in SWAPS.items():
        text = text.replace(old, new)
    words = re.findall(r"[a-zA-Z]+", text)
    if not SAFE_LINE.match(text) or HUGE_POWER.search(text):
        return None
    if any(len(word) > 2 and word.lower() not in KNOWN_NAMES for word in words):
        return None   # prose, not math
    sides = [parse_side(side) for side in text.split("=")]
    if len(sides) > 2 or any(side is None for side in sides):
        return None
    if len(sides) == 2:
        return ("equation", sides[0] - sides[1], sides[0])   # kind, lhs - rhs, lhs
    return ("expression", sides[0])


def same_solutions(a, b):
    """Do the equations a = 0 and b = 0 say the same thing? True / False / None (cannot tell)."""
    symbols = a.free_symbols | b.free_symbols
    if not symbols:   # pure arithmetic such as "20 - 5 = 15": is the new line true?
        return bool(sympy.simplify(b) == 0)
    if len(symbols) == 1:
        x = symbols.pop()
        before, after = sympy.solveset(a, x), sympy.solveset(b, x)
        solved = all(s.is_FiniteSet or s.is_empty or s == sympy.S.Complexes for s in (before, after))
        return bool(before == after) if solved else None
    if sympy.simplify(a) == 0 or sympy.simplify(b) == 0:
        return None
    ratio = sympy.simplify(a / b)   # several unknowns: the same equation up to a constant factor
    return True if ratio.is_number and ratio.is_finite and ratio != 0 else None


BINDING = re.compile(r"^([a-zA-Z])\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)$")


def bindings_in(text: str) -> dict:
    """'a = 2, b = 4, c = 2' or 'let k = 3' -> {a: 2, b: 4, c: 2}; {} for any other line."""
    text = re.sub(r"^\s*(let|where|with)\s+", "", text.strip(), flags=re.IGNORECASE)
    parts = [part.strip() for part in re.split(r",|;|\band\b", text) if part.strip()]
    found = {}
    for part in parts:
        match = BINDING.match(part)
        if not match:
            return {}
        found[sympy.Symbol(match.group(1))] = sympy.Rational(match.group(2))
    return found


def is_annotation(parsed, text: str) -> bool:
    """An operation written between two lines ("- 7   - 7", "+ 5  + 5", "/3  /3"): a number-only
    expression or one that starts with an operator. Not a step, so never a predecessor."""
    if parsed is None or parsed[0] != "expression":
        return False
    return not parsed[1].free_symbols or bool(re.match(r"^\s*[-+*/]", text))


def bound(parsed, bindings: dict):
    """The parsed line with the known values substituted in."""
    if parsed is None or not bindings:
        return parsed
    return (parsed[0],) + tuple(expr.subs(bindings) for expr in parsed[1:])


def follows(prev, cur):
    """Does line `cur` follow from line `prev`? True / False, or None when SymPy cannot tell."""
    if prev is None or cur is None or prev[0] != cur[0]:
        return None
    try:
        if cur[0] == "expression":
            return bool(sympy.simplify(prev[1] - cur[1]) == 0)
        if sympy.simplify(prev[2] - cur[2]) == 0:   # same left-hand side: the right-hand sides must agree
            return bool(sympy.simplify(prev[1] - cur[1]) == 0)
        return same_solutions(prev[1], cur[1])
    except Exception:
        return None


def combine(line: dict, step) -> None:
    """Merge the model's verdict with SymPy's view of the step (see the table above).

    Only an error that SymPy confirms keeps the verdict "error" (and so may be
    buzzed or spoken). An error SymPy disputes, or cannot check, is shown as
    "unclear" with the softer message and is never spoken."""
    model = line["verdict"]
    valid = model in ("correct", "consistent")   # both mean "this step follows"
    agree = (valid and step is True) or (model == "error" and step is False)
    soften = model == "error" and step is not False or valid and step is False
    line.setdefault("model_verdict", model)
    line["sympy"] = {True: "follows", False: "breaks", None: "unchecked"}[step]
    line["confidence"] = "high" if agree else "low"
    if soften:
        line.update(verdict="unclear", reason=SOFT_REASON, hint=SOFT_HINT, hint2="", mistake="none")
        for key in [k for k in line if k.startswith("hint_") or k.startswith("hint2_")]:
            line[key] = ""


def carry_left_sides(lines: list[dict]) -> list[str]:
    """Texts to parse: a line that starts with "=" continues the previous
    left-hand side (after "y = 2(x+2)", the line "= 2x + 4" means "y = 2x + 4")."""
    texts, left = [], ""
    for line in lines:
        text = line["text"].strip()
        if text.startswith("=") and left:
            text = left + " " + text
        if "=" in text:
            left = text.split("=", 1)[0].strip()
        texts.append(text)
    return texts


def second_opinion(lines: list[dict]) -> None:
    """Check each line against the nearest readable line above it with SymPy
    (crossed-out or unreadable lines are skipped over) and fold that into the
    verdicts. A line that does not follow from the wrong line above it but does
    follow from the last good line before the mistake is a restart: the
    mistake is marked superseded and the chain is clean again."""
    parsed = [parse_line(text) for text in carry_left_sides(lines)]
    reference = None     # the parsed line to judge against
    clean = None         # the last good parsed line before the first mistake
    first_error = None   # index of the mistake a restart would supersede
    bindings = {}        # values the student assigned to symbols ("a = 2, b = 4, c = 2"), this problem only
    unknowns = parsed[0][1].free_symbols if parsed and parsed[0] else set()   # the problem's own unknowns are never bindings
    for i, line in enumerate(lines):
        if line["crossed_out"]:   # kept with its own verdict, never checked, never a predecessor
            line.setdefault("model_verdict", line["verdict"])
            line.update(sympy="unchecked", confidence="low", hint="", hint2="")
            continue
        if line["new_problem"]:   # a fresh problem on the same page: nothing carries forward
            reference = clean = first_error = None
            bindings = {}
            unknowns = parsed[i][1].free_symbols if parsed[i] else set()
        current = bound(parsed[i], bindings)
        step = follows(bound(reference, bindings), current) if reference is not None else None
        if step is False and first_error is not None and follows(bound(clean, bindings), current) is True:
            lines[first_error]["superseded"] = True
            line.update(verdict="correct", reason="A fresh attempt that follows from the line before the slip.")
            first_error, step = None, True
        elif first_error is None and line["verdict"] == "consistent":
            line.update(verdict="correct", reason="Follows from the line above.")   # the chain is clean again
        combine(line, step)
        assigned = {symbol: value for symbol, value in bindings_in(line["text"]).items() if symbol not in unknowns}
        # Only a line SymPy can read becomes the predecessor. An operation annotation
        # ("- 7   - 7", "÷3  ÷3") or a bindings line is not a step: the last real
        # equation above stays the reference, so the next line is still checked.
        annotation = is_annotation(parsed[i], line["text"])
        if line["model_verdict"] != "unclear" and not assigned and parsed[i] is not None and not annotation:
            reference = parsed[i]
        if line["verdict"] == "error" and first_error is None:
            first_error = i
        if first_error is None and line["verdict"] != "unclear" and parsed[i] is not None and not annotation:
            clean = parsed[i]
        bindings.update(assigned)
    if lines and lines[0]["verdict"] == "correct":
        lines[0]["confidence"] = "high"   # the problem statement has nothing above it to check against

# ---------------------------------------------------------------- /ask helpers


def describe_lines(lines: list[dict]) -> str:
    """The last check, as text the model can refer to by line number."""
    rows = [f"Line {l.get('index', 0) + 1}: {l.get('text', '')} [{l.get('verdict', '')}: {l.get('reason', '')}]"
            for l in lines]
    return "What you read on the page a moment ago:\n" + "\n".join(rows) if rows else ""


def describe_history(history: list[dict]) -> str:
    rows = [f"{turn.get('role', 'student').title()}: {turn.get('text', '')}" for turn in history]
    return "Earlier in this conversation:\n" + "\n".join(rows) if rows else ""

# ---------------------------------------------------------------- routes


@app.get("/")
def index() -> FileResponse:
    # no-store: the phone must always load the live page. Without it, Chrome on
    # an offline phone can show a saved snapshot whose buttons do nothing.
    return FileResponse(INDEX_HTML, headers={"Cache-Control": "no-store"})


@app.get("/healthz")
def healthz() -> dict:
    """Liveness for Cloud Run and load balancers: no model call, no secrets."""
    return {"ok": True, "source": FRAME_SOURCE, "model": MODEL}


@app.get("/source")
def frame_source() -> dict:
    """The default frame source and whether a desk camera is configured / sending frames."""
    return {"source": FRAME_SOURCE, "reader": READER_URL or None,
            "rtsp": {"configured": camera is not None, "connected": bool(camera and camera.frames),
                     "crop": list(camera.crop) if camera and camera.crop else None,
                     "age_s": round(time.time() - camera._ts, 1) if camera and camera.frames else None}}


@app.get("/frame.jpg")
def frame_jpg() -> Response:
    """The newest (cropped) camera frame in rtsp mode; 503 until the camera has sent one."""
    if camera is None:
        raise HTTPException(status_code=404, detail="no desk camera configured (MEMHIR_RTSP_URL)")
    frame, ts = camera.get_latest_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="no frame from the camera yet")
    from sources.rtsp_source import to_jpeg
    return Response(to_jpeg(frame, max_side=FRAME_MAX_SIDE), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Frame-Time": f"{ts:.3f}"})


@app.post("/check")
def check(req: CheckRequest) -> dict:
    started = time.perf_counter()
    step_mode = req.mode != "global"
    prompt = prompt_for(CHECK_PROMPT if step_mode else GLOBAL_PROMPT, req.hint_lang)
    jpeg = decode_image(req.image)
    key = cache_key(jpeg, req.mode, req.hint_lang)
    try:
        raw = generate_with_fallback([types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt], schema_for(req.hint_lang))
        result = clean_result(raw, second_opinion_on=step_mode, hint_lang=req.hint_lang)
        result["mode"] = "step" if step_mode else "global"
        if step_mode:
            result = second_reading(jpeg, result, req.hint_lang)
        remember_result(key, result)
    except HTTPException as exc:
        result = recall_result(key)
        if result is None:
            raise
        print(f"every model failed ({exc.detail}); serving the saved result for this image")
        result = dict(result, cached=True)
    result["server_ms"] = round((time.perf_counter() - started) * 1000)
    latest.update(at=time.time(), image=base64.b64encode(jpeg).decode(), result=result)
    return result


@app.post("/state")
def state(req: StateUpdate) -> dict:
    """The phone reports what it said or showed; the laptop screen mirrors it."""
    latest["state"].update(req.model_dump(exclude_none=True))
    latest["at"] = time.time()
    return {"ok": True}


@app.get("/latest")
def get_latest() -> dict:
    return latest


@app.post("/clear")
def clear() -> dict:
    """New session: forget the last check so the laptop screen clears too."""
    latest.update(at=time.time(), image="", result=None, state={})
    return {"ok": True}


@app.post("/rejudge")
def rejudge(req: RejudgeRequest) -> dict:
    """The student corrected a misread line: judge the confirmed text, no photo."""
    if not any(text.strip() for text in req.lines):
        raise HTTPException(400, "lines are empty")
    work = "\n".join(f"Line {i + 1}: {text}" for i, text in enumerate(req.lines))
    result = clean_result(generate_with_fallback([prompt_for(REJUDGE_PROMPT, req.hint_lang), work], schema_for(req.hint_lang)),
                          hint_lang=req.hint_lang)
    for line, text in zip(result["lines"], req.lines):
        line["text"] = text   # the student's word is final
    if latest["result"]:   # keep the laptop screen's boxes: re-judged verdicts on the same frame
        for old, new in zip(latest["result"]["lines"], result["lines"]):
            new["bbox"] = old["bbox"]
        latest.update(at=time.time(), result=result)
    return result


@app.get("/warmup")
def warmup() -> dict:
    """One tiny model call so the first real check is not the slow one."""
    started = time.perf_counter()
    result = generate_with_fallback(['Reply with JSON {"answer": "ready"}'], ASK_SCHEMA)
    return {"model": result.get("model", ""), "ms": round((time.perf_counter() - started) * 1000)}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(400, "question is empty")
    parts = [image_part(req.image)] if req.image else []
    note = ASK_LANG_NOTES.get(req.lang, "")
    parts += [ASK_PROMPT, note, describe_lines(req.lines), describe_history(req.history),
              "The student asks: " + req.question.strip()]
    result = generate_with_fallback([p for p in parts if p], ASK_LOCAL_SCHEMA if note else ASK_SCHEMA)
    answer = {"answer": str(result.get("answer", ""))}
    if note:
        answer["answer_local"] = str(result.get("answer_local", "") or "")
    return answer


@app.post("/solve")
def solve(req: SolveRequest) -> dict:
    if not req.problem.strip():
        raise HTTPException(400, "problem is empty")
    work = "\n".join(req.work) or "(nothing yet)"
    parts = [SOLVE_PROMPT, f"The problem: {req.problem.strip()}", f"The student's own work, line by line:\n{work}"]
    result = generate_with_fallback(parts, SOLVE_SCHEMA)
    steps = [{"write": str(s.get("write", "")), "say": str(s.get("say", ""))} for s in result.get("steps", [])]
    return {"problem": req.problem.strip(), "steps": steps, "answer": str(result.get("answer", ""))}


@app.post("/practice")
def practice(req: PracticeRequest) -> dict:
    if not req.problem.strip():
        raise HTTPException(400, "problem is empty")
    parts = [PRACTICE_PROMPT, f"The student's problem: {req.problem.strip()}"]
    if req.work:
        parts.append("The student's work, top to bottom:\n" + "\n".join(req.work))
    if req.mistake and req.mistake != "none":
        parts.append(f"The mistake they made: {req.mistake}")
    result = generate_with_fallback(parts, PRACTICE_SCHEMA)
    return {"problems": [str(p) for p in result.get("problems", [])][:3]}
