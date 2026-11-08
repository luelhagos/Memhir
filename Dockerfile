# Memhir, browser (Home) mode, for Cloud Run. The desk-camera (Classroom) mode
# runs on the classroom's own server, not here.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY main.py .
COPY static/ static/
COPY sources/ sources/
COPY test_images/typed/ test_images/typed/

# Secrets (GEMINI_API_KEY) come from the environment at run time; nothing is baked in.
# Cloud Run sets $PORT. One worker: /latest and the result cache are per-process state.
CMD exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1
