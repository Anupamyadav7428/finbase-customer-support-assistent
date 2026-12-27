
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    CHROMA_DB_PATH=/var/data/chroma_db

WORKDIR /workspace/backend

COPY backend/requirements-docker.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /workspace/chroma_db /workspace/backend/data /var/data/chroma_db \
    && chown -R app:app /workspace \
    && chown -R app:app /var/data

USER app

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
