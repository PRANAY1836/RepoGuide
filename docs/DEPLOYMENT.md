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
The image sets `APP_ENV=production`, runs as an unprivileged user and stores SQLite files in
`/app/data`. Set `INGEST_API_KEY` in your shell first; the container exits without it.

```powershell
docker build -t repoguide .
```

```powershell
docker run --rm -p 8000:8000 -e INGEST_API_KEY -v repoguide-data:/app/data repoguide
```

A bind-mounted host directory must be writable by UID 10001.

## Production requirements
- Deployed environments **must** set `APP_ENV=production` and a non-empty `INGEST_API_KEY`.
  The application refuses to start in production with an empty or whitespace-only key.
- These routes require the key in the `X-API-Key` header:
  - `/api/v1/repos/*`
  - `/api/v1/github/diff`
  - `/api/v1/graph/*`
  - `/api/v1/investigations*`
- Other routes (health, status, diagnose, retrieval inspect, agent investigate and the API
  docs) are **not** authenticated. Restrict them at the network or proxy layer if needed.
- One shared key is checked; there are no user accounts or per-tenant permissions. The bundled
  React frontend does not send the key, so its history view stays empty in production.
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
