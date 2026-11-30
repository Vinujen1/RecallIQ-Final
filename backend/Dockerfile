# RecallIQ API (FastAPI + the ml/ retrieval package), CPU-only.
#
# Build context is backend/; the ml/ package comes in through the named context "ml"
# (see compose.yaml `additional_contexts`). Only Python sources are copied: the SQLite
# database and model artifacts are mounted read-only at runtime, never baked into the image.
#
# Layout inside the image mirrors the repository, so app/config.py's REPO_ROOT resolves to
# /app and every default path (data/processed, ml/artifacts) works without overrides.

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Hugging Face cache for the pretrained MiniLM encoder (Model A), kept in a named volume.
    HF_HOME=/home/app/.cache/huggingface

RUN groupadd --system app && useradd --system --gid app --create-home app

WORKDIR /app

# CPU-only torch first: the default PyPI wheel pulls several GB of CUDA libraries.
# Same version as the tested local environment (torch 2.15.0+cpu).
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"

COPY --from=ml requirements.txt /tmp/ml-requirements.txt
COPY requirements.txt /tmp/backend-requirements.txt
RUN pip install -r /tmp/ml-requirements.txt -r /tmp/backend-requirements.txt

# Local ml/ package: sources only (no artifacts, runs, or egg-info).
COPY --from=ml pyproject.toml /app/ml/pyproject.toml
COPY --from=ml recall_data /app/ml/recall_data
COPY --from=ml retrieval /app/ml/retrieval
COPY --from=ml evaluation /app/ml/evaluation
COPY --from=ml training /app/ml/training
COPY --from=ml verification /app/ml/verification
COPY --from=ml reports /app/ml/reports
COPY --from=ml rag /app/ml/rag
RUN pip install --no-deps /app/ml \
    && rm -rf /app/ml/build /app/ml/*.egg-info

COPY app /app/backend/app

# Mount points for the read-only volumes, and a writable HF cache owned by the app user.
RUN mkdir -p /app/data/processed /app/ml/artifacts "$HF_HOME" \
    && chown -R app:app /home/app/.cache

USER app
WORKDIR /app/backend

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
