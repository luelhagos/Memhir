# The fine-tuned handwriting reader as a service: training/serve_reader.py with the
# Tinker SDK inside. Sampling runs on Tinker; this container only renders prompts.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOST=0.0.0.0
WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install tinker tinker-cookbook pillow python-dotenv
COPY serve_reader.py eval.py ./
# TINKER_API_KEY and MEMHIR_READER_PATH come from the environment at run time.
CMD exec python serve_reader.py --host 0.0.0.0 --port ${PORT:-8080}
