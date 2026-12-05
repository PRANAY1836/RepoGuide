# Multi-stage Dockerfile for RepoGuide Backend
FROM python:3.11-slim AS base

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY eval/ ./eval/

EXPOSE 8000

# Production by default: the app refuses to start unless INGEST_API_KEY is supplied.
ENV APP_ENV=production

# Run unprivileged; only the SQLite data directory needs to be writable.
RUN useradd --system --uid 10001 --no-create-home appuser \
    && mkdir -p /app/data \
    && chown appuser /app/data
USER appuser

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]