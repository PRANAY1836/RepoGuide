"""Embedding persistence in the same SQLite database as the snapshots and chunks."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.errors import RepoGuideError


class IndexStore:
    """Create after ``RepoStore`` and ``ProcessingStore``, which own the parent tables."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                -- A foreign key needs a unique parent column; chunk ids already hash repo_id.
                CREATE UNIQUE INDEX IF NOT EXISTS idx_repo_chunks_chunk_id
                    ON repo_chunks (chunk_id);
                CREATE TABLE IF NOT EXISTS repo_chunk_embeddings (
                    chunk_id TEXT NOT NULL,
                    repo_id INTEGER NOT NULL,
                    embedding_model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    vector_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (chunk_id, embedding_model),
                    FOREIGN KEY (chunk_id) REFERENCES repo_chunks(chunk_id) ON DELETE CASCADE,
                    FOREIGN KEY (repo_id) REFERENCES repos(repo_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_embeddings_repo_model
                    ON repo_chunk_embeddings (repo_id, embedding_model);
                CREATE INDEX IF NOT EXISTS idx_embeddings_repo_model_hash
                    ON repo_chunk_embeddings (repo_id, embedding_model, content_hash);
                """
            )

    def load_chunks(self, repo_id: int, model: str | None = None) -> list[dict[str, object]]:
        """A repository's chunks, each with ``vector_blob`` for ``model`` (or None)."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.repo_id, c.commit_sha, c.file_path, c.language,
                       c.symbol_name, c.symbol_type, c.start_line, c.end_line, c.content,
                       c.content_hash, e.vector_blob
                FROM repo_chunks c
                LEFT JOIN repo_chunk_embeddings e
                  ON e.chunk_id = c.chunk_id AND e.repo_id = c.repo_id AND e.embedding_model = ?
                WHERE c.repo_id = ?
                ORDER BY c.file_path, c.start_line, c.chunk_id
                """,
                (model, repo_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def cached_hashes(self, repo_id: int, model: str) -> set[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT DISTINCT content_hash FROM repo_chunk_embeddings "
                "WHERE repo_id = ? AND embedding_model = ?",
                (repo_id, model),
            ).fetchall()
        return {r["content_hash"] for r in rows}

    def save(self, repo_id: int, model: str, new_vectors: dict[str, list[float]]) -> None:
        """Atomically give every current chunk a vector, from ``new_vectors`` or the cache."""
        now = datetime.now(UTC).isoformat()
        fresh = {
            content_hash: np.asarray(vector, dtype="<f4").tobytes()
            for content_hash, vector in new_vectors.items()
        }
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            cached = {
                r["content_hash"]: r["vector_blob"]
                for r in conn.execute(
                    "SELECT content_hash, vector_blob FROM repo_chunk_embeddings "
                    "WHERE repo_id = ? AND embedding_model = ?",
                    (repo_id, model),
                )
            }
            chunks = conn.execute(
                "SELECT chunk_id, content_hash FROM repo_chunks WHERE repo_id = ?", (repo_id,)
            ).fetchall()
            rows = []
            for chunk in chunks:
                blob = fresh.get(chunk["content_hash"]) or cached.get(chunk["content_hash"])
                if blob is None:
                    break
                rows.append(
                    (chunk["chunk_id"], repo_id, model, len(blob) // 4,
                     chunk["content_hash"], blob, now)
                )
            if not chunks or len(rows) != len(chunks):
                raise RepoGuideError(
                    "The repository changed while it was being indexed. Retry the request.",
                    code="INDEX_CONFLICT",
                    status_code=409,
                )
            conn.executemany(
                "INSERT OR IGNORE INTO repo_chunk_embeddings (chunk_id, repo_id, "
                "embedding_model, dimensions, content_hash, vector_blob, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
