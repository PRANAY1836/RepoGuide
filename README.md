# RepoGuide

Ask anything about your codebase. Understand how it works. See the evidence behind every answer.

RepoGuide ingests a public GitHub repository or a ZIP archive, indexes its code, and answers
questions with Gemini using only retrieved chunks. Each citation is checked against the text it
quotes. A verified citation proves the quote is where it says it is, not that the reasoning
drawn from it is right. CI-failure diagnosis is a secondary feature.

## Architecture

| Stage | Where | What it does |
|---|---|---|
| Ingest | `app/ingest/` | Bounded download or upload, ZIP guards, file filtering. Nothing is executed. |
| Process | `app/processing/` | Tree-sitter chunking and import extraction |
| Index and search | `app/indexing/` | Code-aware BM25, embeddings, exact cosine, Reciprocal Rank Fusion |
| Answer | `app/qa/` | Query decomposition, 1-hop import expansion, grounded Q&A, citation checks, Learning Mode, log redaction |
| API | `app/main.py` | FastAPI, shared API key, SQLite rate limits |
| UI | `streamlit_app.py`, `app/ui_client.py` | Streamlit client that uses only the HTTP API |
| Evaluation | `eval/repo_eval.py` | Offline retrieval and citation measurements |

Storage is SQLite under `DATA_DIR` (default `./data`). `frontend/` holds an older React
interface for CI diagnosis; it is not part of the RepoGuide UI.

## Run locally

Commands are for PowerShell, from the repository root.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` for answers and semantic search.
Without it, ingest, process, lexical search and heuristic CI diagnosis still work.

Backend:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Streamlit UI, in a second terminal:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

React UI (Node 18+), in a second terminal, as an alternative to Streamlit. It serves
`http://localhost:5173` and proxies API calls to the backend on `127.0.0.1:8000`:

```powershell
npm --prefix frontend install
```

```powershell
npm --prefix frontend run dev
```

`npm --prefix frontend run build` type-checks and writes static files to `frontend/dist`.
That output has no proxy of its own: serve it from the same origin as the API. The backend
does this itself: when `frontend/dist/index.html` exists it serves the UI at `/`
(`FRONTEND_DIST_DIR` overrides the location), so http://127.0.0.1:8000 opens the app.

Evaluation (temporary database, no network, `data/` untouched):

```powershell
.venv\Scripts\python.exe -m eval.repo_eval
```

Add `--json` for per-question results.

Tests:

```powershell
.venv\Scripts\python.exe -m pytest -q -rsxXfE
```

## API

"Key" means the `X-API-Key` header is required when `INGEST_API_KEY` is set. With
`PUBLIC_DEMO_MODE=true` only `GET /api/v1/github/diff`, `DELETE /api/v1/repos/{repo_id}`,
`GET /api/v1/investigations*` and `POST /api/v1/graph/*` still need it, and `/index`, `/search`
(except lexical), `/ask`, `/learn` and the diagnosis routes also count against the demo limits:
see [Public demo mode](docs/DEPLOYMENT.md#public-demo-mode).

| Method and path | Key | Rate limit |
|---|---|---|
| `GET /health`, `GET /ready`, `GET /api/v1/status` | no | none |
| `GET /`, `GET /assets/*` (built UI, when `frontend/dist` exists) | no | none |
| `GET /api/v1/repos` | yes | none |
| `POST /api/v1/repos/ingest`, `POST /api/v1/repos/upload` | yes | `INGEST_RATE_LIMIT` |
| `GET /api/v1/repos/{repo_id}/files`, `/chunks`, `/relationships` | yes | none |
| `DELETE /api/v1/repos/{repo_id}` | yes | none |
| `POST /api/v1/repos/{repo_id}/process`, `/index`, `/search`, `/ask`, `/learn` | yes | `REPO_RATE_LIMIT` |
| `GET /api/v1/github/diff` | yes | `INGEST_RATE_LIMIT` |
| `POST /api/v1/graph/entity`, `/edge`; `GET /api/v1/graph/traverse/{entity_id}` | yes | none |
| `GET /api/v1/investigations`, `/{investigation_id}` | yes | none |
| `POST /diagnose`, `POST /api/v1/diagnose` | yes | none |
| `POST /api/v1/retrieval/inspect`, `POST /api/v1/agent/investigate` | yes | none |

Limits are per client address per 15 minutes. `REPO_RATE_LIMIT` (default 60) is one allowance
shared by the five routes. Behind a proxy, or behind the Streamlit server, all users share one
address and therefore one allowance.

**Before exposing the API publicly:** set `INGEST_API_KEY` (or opt in to public demo mode); every route that can spend Gemini
quota or write data then needs it. The routes marked "no" key stay open (health, status, docs
and the static UI). The diagnosis routes have no rate limit of their own beyond the key.

## Streamlit settings

Read from the environment of the Streamlit process (not from `.env` or `secrets.toml`):

- `REPOGUIDE_API_URL`: backend address, default `http://127.0.0.1:8000`.
- `REPOGUIDE_LOCK_API_URL=true` or `APP_ENV=production`: the address is shown read-only, so
  visitors cannot make the UI server send requests elsewhere. Set one of these when hosting.

The UI has no login of its own. The sidebar shows an API Key box only when the backend has
`INGEST_API_KEY` set, and anyone who can open the UI can try a key there.

## ZIP safety

Archives are capped by compressed size, uncompressed size, file size and entry count (50,000).
The count declared in the end-of-central-directory record is checked before the archive is
opened; it includes directory entries. An archive that understates its count is only caught
after `zipfile` has read its directory, bounded by the size cap.

## Evaluation

Measured offline with `LocalEmbeddingProvider`, a hashed bag-of-tokens embedder that is **not
semantic**. These numbers are a baseline, not what live `gemini-embedding-001` would score; that
has not been measured. The set is small: 15 questions over a 15-file fixture (40 chunks), written
for this project, so treat differences of a few points as noise.

| Mode | Recall@5 | MRR | nDCG@5 | Context recall | Context files |
|---|---|---|---|---|---|
| lexical | 0.833 | 0.702 | 0.726 | 0.889 | 5.1 |
| hybrid | 0.922 | 0.778 | 0.798 | 0.944 | 6.1 |
| multihop | 0.922 | 0.806 | 0.811 | 0.989 | 10.5 |

Citation check: 80/80 valid citations accepted, 280/280 fabricated citations rejected.

- Recall@5, MRR and nDCG@5 rank distinct files by their first retrieved chunk (`top_k=8` chunks).
- Context recall counts every file handed to the model. Multihop does **not** improve Recall@5;
  its gain is in context recall, and it reads about 10.5 of the 15 files to get it.
- On cross-file flow questions Recall@5 is 0.611 for both hybrid and multihop; context recall is
  0.722 and 0.944.

See `docs/DEPLOYMENT.md` for Docker and single-URL Render deployment.
