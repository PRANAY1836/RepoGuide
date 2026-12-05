# RepoGuide — Project Context & Rules

- **Official Name:** RepoGuide (formerly BuildSleuth; local folder & GitHub slug rename are deferred manual steps).
- **Product Direction:** General-purpose, evidence-grounded GitHub/ZIP repository intelligence platform using RAG + Gemini. CI-failure diagnosis is retained only as a secondary question category, not the main product.
- **Workflow:** Gemini handles architecture/planning/review; Claude Code implements approved milestones locally; User approves every stage and every Git commit/push.
- **Repo Root:** `P:\Claude.env\BuildSleuth_Starter\BuildSleuth_Starter` (branch `main`).
- **Completed Milestones (committed locally, 188 tests passing):**
  - Stage 2: Hardened GitHub zipball ingestion (`app/ingest/`).
  - Milestone 0: Secured `GET /api/v1/github/diff` and isolated tests (`tests/conftest.py` blocks live `httpx` and redirects `DATA_DIR` to temp dirs).
  - Milestone 1A: Rebranded codebase/docs/UI/Docker to RepoGuide; secured `/api/v1/graph/*` & `/api/v1/investigations*`; bounded `max_hops` (1–5); hardened `Dockerfile` (`APP_ENV=production`, UID 10001).
  - Milestone 1B: Added `POST /api/v1/repos/upload` with pre-body `upload_guard.py` and shared `spool.py`.
- **Hard Rules for Every Task:**
  - Never modify or delete `data/` or print `.env` / secrets.
  - Never execute untrusted code from ingested repositories.
  - Never stage, commit, push, or reset Git unless explicitly asked.
  - Always verify full `pytest -q -rsxXfE` passes both online and offline (`HTTP_PROXY=http://127.0.0.1:9`) and confirm `data/` is untouched.
