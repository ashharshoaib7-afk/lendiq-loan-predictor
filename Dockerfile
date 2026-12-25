FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    HOST=0.0.0.0 \
    LENDIQ_DB_PATH=/app/data/lendiq.db \
    LENDIQ_ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY artifacts ./artifacts
COPY app ./app
COPY static ./static
COPY artifacts ./artifacts
COPY data ./data

RUN mkdir -p /app/data \
    && if [ ! -f /app/artifacts/model_bundle.joblib ]; then python -m app.ml.train; fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\",\"8000\")}/api/health')"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
