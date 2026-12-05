# BuildSleuth — Public Deployment Guide

## Local Execution
1. Clone repository and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-dev.txt
   ```

## Production requirements
- Set `APP_ENV=production` **and** a non-empty `INGEST_API_KEY`. The application refuses to
  start in production with an empty or whitespace-only key, so the repository endpoints
  (`/api/v1/repos/*`) cannot be exposed unauthenticated by accident.
- Clients send the key in the `X-API-Key` header. One shared key is checked; there are no
  user accounts or per-tenant permissions.
- Ingest is rate limited per connecting client address (`INGEST_RATE_LIMIT` per 15 minutes).
  Behind a reverse proxy every user shares the proxy's address, so tune it accordingly.
- `INGEST_MAX_SNAPSHOTS` caps stored snapshots; remove old ones with
  `DELETE /api/v1/repos/{repo_id}`.
- Local development: leave `INGEST_API_KEY` empty and the endpoints stay open.
