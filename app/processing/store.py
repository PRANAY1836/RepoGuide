"""Chunk and relationship tables in the same SQLite database as the ingested snapshots."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import astuple, fields
from pathlib import Path

from app.processing.models import Chunk, Relationship

_CHUNK_COLUMNS = ", ".join(f.name for f in fields(Chunk))
_CHUNK_MARKS = ", ".join("?" for _ in fields(Chunk))


class ProcessingStore:
    """Rows cascade-delete with their repository. Create ``RepoStore`` first (it owns ``repos``)."""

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
                CREATE TABLE IF NOT EXISTS repo_chunks (
                    chunk_id TEXT NOT NULL,
                    repo_id INTEGER NOT NULL,
                    commit_sha TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    symbol_name TEXT,
                    symbol_type TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    PRIMARY KEY (repo_id, chunk_id),
                    FOREIGN KEY (repo_id) REFERENCES repos(repo_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_repo_chunks_path
                    ON repo_chunks (repo_id, file_path);
                CREATE INDEX IF NOT EXISTS idx_repo_chunks_symbol
                    ON repo_chunks (repo_id, symbol_name);
                CREATE TABLE IF NOT EXISTS repo_relationships (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id INTEGER NOT NULL,
                    source_path TEXT NOT NULL,
                    target TEXT NOT NULL,
                    relation_type TEXT NOT NULL,
                    line_number INTEGER NOT NULL,
                    FOREIGN KEY (repo_id) REFERENCES repos(repo_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_repo_relationships_source
                    ON repo_relationships (repo_id, source_path);
                """
            )

    def replace(
        self, repo_id: int, chunks: Iterable[Chunk], relationships: Iterable[Relationship]
    ) -> bool:
        """Atomically swap in a repository's results. False if it no longer exists."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM repos WHERE repo_id = ?", (repo_id,)).fetchone() is None:
                return False
            # Deleting chunks cascades to their embeddings (see app/indexing). Hold the
            # vectors aside so unchanged contents are never embedded again.
            has_embeddings = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'repo_chunk_embeddings'"
            ).fetchone()
            if has_embeddings:
                conn.execute(
                    "CREATE TEMP TABLE kept AS SELECT embedding_model, dimensions, content_hash, "
                    "vector_blob, created_at FROM repo_chunk_embeddings WHERE repo_id = ? "
                    "GROUP BY embedding_model, content_hash",
                    (repo_id,),
                )
            conn.execute("DELETE FROM repo_chunks WHERE repo_id = ?", (repo_id,))
            conn.execute("DELETE FROM repo_relationships WHERE repo_id = ?", (repo_id,))
            conn.executemany(
                f"INSERT INTO repo_chunks ({_CHUNK_COLUMNS}) VALUES ({_CHUNK_MARKS})",
                (astuple(c) for c in chunks),
            )
            conn.executemany(
                "INSERT INTO repo_relationships "
                "(repo_id, source_path, target, relation_type, line_number) VALUES (?, ?, ?, ?, ?)",
                ((repo_id, *astuple(r)) for r in relationships),
            )
            if has_embeddings:
                conn.execute(
                    "INSERT INTO repo_chunk_embeddings (chunk_id, repo_id, embedding_model, "
                    "dimensions, content_hash, vector_blob, created_at) "
                    "SELECT c.chunk_id, c.repo_id, k.embedding_model, k.dimensions, "
                    "c.content_hash, k.vector_blob, k.created_at "
                    "FROM repo_chunks c JOIN temp.kept k ON k.content_hash = c.content_hash "
                    "WHERE c.repo_id = ?",
                    (repo_id,),
                )
        return True

    def _page(
        self,
        table: str,
        columns: str,
        order: str,
        filters: dict[str, object],
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, object]], int]:
        # Table and column names are fixed by the callers below; only values are user input.
        active = {key: value for key, value in filters.items() if value is not None}
        where = " AND ".join(f"{key} = ?" for key in active)
        params = list(active.values())
        with closing(self._connect()) as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT {columns} FROM {table} WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [dict(r) for r in rows], int(total)

    def list_chunks(
        self,
        repo_id: int,
        limit: int,
        offset: int,
        file_path: str | None = None,
        language: str | None = None,
        symbol_name: str | None = None,
    ) -> tuple[list[dict[str, object]], int]:
        filters = {
            "repo_id": repo_id, "file_path": file_path,
            "language": language, "symbol_name": symbol_name,
        }
        return self._page(
            "repo_chunks", _CHUNK_COLUMNS, "file_path, start_line, chunk_id",
            filters, limit, offset,
        )

    def list_relationships(
        self, repo_id: int, limit: int, offset: int, source_path: str | None = None
    ) -> tuple[list[dict[str, object]], int]:
        return self._page(
            "repo_relationships",
            "repo_id, source_path, target, relation_type, line_number",
            "source_path, line_number, id",
            {"repo_id": repo_id, "source_path": source_path},
            limit,
            offset,
        )
