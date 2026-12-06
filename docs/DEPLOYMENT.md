# RepoGuide — Public Deployment Guide

## Local Execution
1. Clone repository and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-dev.txt
   ```

2. Run the API (development mode, no key needed):
   ```powershell
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

## Docker
The multi-stage `Dockerfile` builds the React UI (`node:22-slim`) and copies `frontend/dist`
into the Python image, where FastAPI serves it at `/`: the UI and the API share one URL. The
image sets `APP_ENV=production`, runs as an unprivileged user (UID 10001), stores SQLite files
in `/app/data` and listens on `$PORT` (default 8000). Set `INGEST_API_KEY` in your shell
first; the container exits without it.

```powershell
docker build -t repoguide .
```

```powershell
docker run --rm -p 8000:8000 -e INGEST_API_KEY -v repoguide-data:/app/data repoguide
```

Then open http://localhost:8000. A bind-mounted host directory must be writable by UID 10001.

## Deploy to Render (Single-URL Docker)
1. Create a **Web Service** from this repository with runtime **Docker**. Render builds the
   `Dockerfile` and sets `PORT=10000`, which the container uses automatically.
2. Set these environment variables:

   | Variable | Value |
   |---|---|
   | `APP_ENV` | `production` (already the image default) |
   | `GEMINI_API_KEY` | your Gemini API key (answers, learning and embeddings) |
   | `INGEST_API_KEY` | a long random shared key; the service refuses to start without it |

3. Set the health check path to `/health`.
4. Optional: attach a persistent disk mounted at `/app/data`. Without one, ingested
   repositories, indexes and history are lost on every deploy or restart.

Open the service URL and share the key with teammates. Each one enters `INGEST_API_KEY`
via the **Settings (key) icon at the bottom left** of the UI; the browser then sends it as
`X-API-Key` with every request. The key lives in session storage, so it is asked for again in
each new browser tab or session.

## Production requirements
- Deployed environments **must** set `APP_ENV=production` and a non-empty `INGEST_API_KEY`.
  The application refuses to start in production with an empty or whitespace-only key.
- These routes require the key in the `X-API-Key` header:
  - `/api/v1/repos/*`
  - `/api/v1/github/diff`
  - `/api/v1/graph/*`
  - `/api/v1/investigations*`
  - `/diagnose` and `/api/v1/diagnose`
  - `/api/v1/retrieval/inspect`
  - `/api/v1/agent/investigate`
- Unauthenticated routes: `/health`, `/ready`, `/api/v1/status`, the API docs (`/docs`,
  `/redoc`, `/openapi.json`) and the static UI (`/`, `/assets/*`). Restrict them at the
  network or proxy layer if needed.
- One shared key is checked; there are no user accounts or per-tenant permissions. The React
  UI sends the key saved in its Settings dialog, kept in the browser's session storage.
- Process, index, search, ask and learn share one allowance per connecting client address
  (`REPO_RATE_LIMIT` per 15 minutes, default 60).
- `POST /api/v1/repos/upload` (multipart fields `file` and optional `repo_name`) ingests a ZIP
  of up to 50 MB. Each distinct archive is a separate snapshot named `upload/<name>`. If a
  reverse proxy sits in front, allow request bodies of that size on this route.
- Ingest (GitHub and upload share one allowance) and diff requests are rate limited per
  connecting client address (`INGEST_RATE_LIMIT` per 15 minutes). Behind a reverse proxy
  every user shares the proxy's address, so tune it accordingly.
- Snapshot quotas are count-based, not byte-based: `INGEST_MAX_SNAPSHOTS` caps how many
  snapshots are stored, not their disk usage. Remove old ones with
  `DELETE /api/v1/repos/{repo_id}`.
- The default database is `data/repoguide.db`. An older `data/buildsleuth.db` is not read or
  migrated; set `SQLITE_DB_PATH` to it to keep that investigation history.
- Local development: leave `INGEST_API_KEY` empty and the routes stay open.
