# RepoGuide: one container serving the API and the built React UI on a single URL.

# ---- Stage 1: build the React UI --------------------------------------------------------
FROM node:22-slim AS frontend-builder

WORKDIR /build/frontend

# Dependencies first, so this layer is reused until package*.json changes.
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

# ---- Stage 2: Python runtime ------------------------------------------------------------
FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY eval/ ./eval/
# FastAPI serves this at "/" (see FRONTEND_DIST_DIR in app/config.py).
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

# Production by default: the app refuses to start unless INGEST_API_KEY is supplied
# (or PUBLIC_DEMO_MODE=true, see docs/DEPLOYMENT.md).
ENV APP_ENV=production

# Run unprivileged; only the SQLite data directory needs to be writable.
RUN useradd --system --uid 10001 --no-create-home appuser \
    && mkdir -p /app/data \
    && chown appuser /app/data
USER appuser

# Platforms set PORT (Render: 10000, Hugging Face Spaces: 7860); 8000 otherwise.
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
