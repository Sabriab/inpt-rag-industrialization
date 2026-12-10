# Multi-stage Dockerfile:
# - target `runtime` (default): lightweight online API + UI (no PDF/OCR deps)
# - target `ingest`: offline ingestion job with Tesseract OCR + PyMuPDF + python-docx

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
WORKDIR /app

# --- Lightweight online runtime (API + Streamlit UI) ---
FROM base AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra api --extra ui --extra sql

COPY src/ src/
COPY apps/ apps/
COPY data/structured/ data/structured/
RUN uv sync --frozen --no-dev --extra api --extra ui --extra sql \
    && useradd -m appuser \
    && mkdir -p /app/.cache/fastembed /app/logs \
    && chown -R appuser:appuser /app

USER appuser
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000 8501
CMD ["uvicorn", "rag_lab.api:app", "--host", "0.0.0.0", "--port", "8000"]

# --- Offline ingestion job (adds Tesseract OCR + PyMuPDF + python-docx) ---
FROM base AS ingest
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra ingest

COPY src/ src/
COPY scripts/ scripts/
COPY data/ data/
RUN uv sync --frozen --no-dev --extra ingest \
    && useradd -m appuser \
    && mkdir -p /app/.cache/fastembed \
    && chown -R appuser:appuser /app

USER appuser
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "scripts/s03_ingest.py"]
