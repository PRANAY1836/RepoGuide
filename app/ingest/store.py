"""SQLite persistence for ingested repositories, kept per (repository, commit)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from app.ingest.errors import IngestError
from app.ingest.service_types import IngestedFile, RepoMetadata, SkippedFile


class RepoStore:
    """Stores file snapshots. Every row is keyed by ``repo_id`` so repositories stay isolated."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        # A generous busy timeout lets concurrent writers queue instead of failing.
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS repos (
                    repo_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slug TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    ref TEXT,
                    github_repo_id INTEGER,
                    default_branch TEXT,
                    description TEXT,
                    html_url TEXT,
                    primary_language TEXT,
                    size_kb INTEGER,
                    is_private INTEGER NOT NULL DEFAULT 0,
                    is_fork INTEGER NOT NULL DEFAULT 0,
                    is_archived INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL,
                    file_count INTEGER NOT NULL,
                    skipped_count INTEGER NOT NULL,
                    total_bytes INTEGER NOT NULL,
                    UNIQUE (slug, commit_sha)
                );
                CREATE TABLE IF NOT EXISTS repo_files (
                    repo_id INTEGER NOT NULL REFERENCES repos(repo_id) ON DELETE CASCADE,
                    path TEXT NOT NULL,
                    language TEXT,
                    size_bytes INTEGER NOT NULL,
                    line_count INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    content TEXT NOT NULL,
                    PRIMARY KEY (repo_id, path)
                );
                CREATE TABLE IF NOT EXISTS repo_skipped (
                    repo_id INTEGER NOT NULL REFERENCES repos(repo_id) ON DELETE CASCADE,
                    path TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    PRIMARY KEY (repo_id, path)
                );
                """
            )

    def save_snapshot(
        self,
        metadata: RepoMetadata,
        commit_sha: str,
        ref: str | None,
        files: list[IngestedFile],
        skipped: list[SkippedFile],
        max_snapshots: int | None = None,
    ) -> tuple[int, bool]:
        """Atomically store a snapshot. Re-ingesting the same commit replaces it in place.

        Returns ``(repo_id, created)``; ``repo_id`` is stable across re-ingests. The write
        lock is taken *before* the existence check, so concurrent ingests of the same
        commit serialise and the later one refreshes the row instead of failing.
        """
        slug = metadata.full_name
        meta = (
            ref, metadata.github_id, metadata.default_branch, metadata.description,
            metadata.html_url, metadata.primary_language, metadata.size_kb,
            int(metadata.is_private), int(metadata.is_fork), int(metadata.is_archived),
        )
        now = datetime.now(timezone.utc).isoformat()
        total_bytes = sum(f.size_bytes for f in files)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT repo_id FROM repos WHERE slug = ? AND commit_sha = ?",
                (slug, commit_sha),
            ).fetchone()
            if row is None:
                if max_snapshots is not None:
                    held = conn.execute("SELECT COUNT(*) FROM repos").fetchone()[0]
                    if held >= max_snapshots:
                        raise IngestError(
                            f"Snapshot limit of {max_snapshots} reached. "
                            "Delete an ingested repository before adding another.",
                            code="SNAPSHOT_QUOTA_EXCEEDED",
                            status_code=507,
                        )
                cur = conn.execute(
                    """
                    INSERT INTO repos (slug, commit_sha, ref, github_repo_id, default_branch,
                                       description, html_url, primary_language, size_kb,
                                       is_private, is_fork, is_archived, ingested_at,
                                       file_count, skipped_count, total_bytes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (slug, commit_sha, *meta, now, len(files), len(skipped), total_bytes),
                )
                repo_id = int(cur.lastrowid)
                created = True
            else:
                repo_id = int(row["repo_id"])
                created = False
                conn.execute("DELETE FROM repo_files WHERE repo_id = ?", (repo_id,))
                conn.execute("DELETE FROM repo_skipped WHERE repo_id = ?", (repo_id,))
                conn.execute(
                    """
                    UPDATE repos SET ref = ?, github_repo_id = ?, default_branch = ?,
                                     description = ?, html_url = ?, primary_language = ?,
                                     size_kb = ?, is_private = ?, is_fork = ?, is_archived = ?,
                                     ingested_at = ?, file_count = ?, skipped_count = ?,
                                     total_bytes = ?
                    WHERE repo_id = ?
                    """,
                    (*meta, now, len(files), len(skipped), total_bytes, repo_id),
                )
            conn.executemany(
                """
                INSERT INTO repo_files (repo_id, path, language, size_bytes,
                                        line_count, sha256, content)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (repo_id, f.path, f.language, f.size_bytes, f.line_count, f.sha256, f.content)
                    for f in files
                ],
            )
            conn.executemany(
                "INSERT INTO repo_skipped (repo_id, path, reason) VALUES (?, ?, ?)",
                [(repo_id, s.path, s.reason) for s in skipped],
            )
        return repo_id, created

    def delete_repo(self, repo_id: int) -> bool:
        """Delete one snapshot and, via cascade, its files and skip records."""
        with closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM repos WHERE repo_id = ?", (repo_id,))
            return cur.rowcount > 0

    def list_repos(self) -> list[dict[str, object]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM repos ORDER BY ingested_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_repo(self, repo_id: int) -> dict[str, object] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM repos WHERE repo_id = ?", (repo_id,)).fetchone()
        return dict(row) if row else None

    def list_files(self, repo_id: int) -> list[dict[str, object]]:
        """File metadata only (no content), ordered by path."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT path, language, size_bytes, line_count, sha256
                FROM repo_files WHERE repo_id = ? ORDER BY path
                """,
                (repo_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_file(self, repo_id: int, path: str) -> dict[str, object] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM repo_files WHERE repo_id = ? AND path = ?", (repo_id, path)
            ).fetchone()
        return dict(row) if row else None

    def list_skipped(self, repo_id: int) -> list[dict[str, object]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT path, reason FROM repo_skipped WHERE repo_id = ? ORDER BY path",
                (repo_id,),
            ).fetchall()
        return [dict(r) for r in rows]
