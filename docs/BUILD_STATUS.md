# RepoGuide Build Status

## Completed
- Hardened GitHub zipball ingestion and ZIP upload, with an entry-count pre-check.
- Tree-sitter chunking and import extraction.
- BM25, embeddings and RRF hybrid search.
- Grounded Gemini Q&A with strict citation verification.
- Multi-hop retrieval, Learning Mode and error-log redaction.
- Streamlit UI over the HTTP API, with a lockable backend URL.
- API key on repository, graph, history and GitHub routes; rate limits on ingest, diff,
  process, index, ask and learn.
- Offline evaluation harness (`eval/repo_eval.py`).

## Verified
- 379 tests passing, 1 warning (Starlette's `httpx` test client deprecation), with and without
  a dead network proxy.
- Offline evaluation, `LocalEmbeddingProvider` (not semantic), 15 questions:

| Mode | Recall@5 | MRR | nDCG@5 | Context recall |
|---|---|---|---|---|
| lexical | 0.833 | 0.702 | 0.726 | 0.889 |
| hybrid | 0.922 | 0.778 | 0.798 | 0.944 |
| multihop | 0.922 | 0.806 | 0.811 | 0.989 |

- Citations: 80/80 valid accepted, 280/280 fabricated rejected.

## Not yet verified
- No live Gemini run: neither `gemini-embedding-001` retrieval nor generated answers.
- Docker image and CI workflow not run for the latest changes.

Architecture, endpoints and commands are in `README.md`.
