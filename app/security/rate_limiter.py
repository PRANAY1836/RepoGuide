"""SQLite sliding-window rate limiter."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path


class SQLiteRateLimiter:
    """Tracks request timestamps per client identifier in SQLite."""

    def __init__(
        self, db_path: Path, max_requests: int = 15, window_seconds: int = 900
    ) -> None:
        self.db_path = db_path
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    client_id TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )
            conn.commit()

    def check_rate_limit(self, client_id: str) -> tuple[bool, int]:
        """Check if client is within rate limits."""
        now = time.time()
        window_start = now - self.window_seconds

        with self._connect() as conn:
            conn.execute(
                "DELETE FROM request_logs WHERE timestamp < ?", (window_start,)
            )

            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM request_logs WHERE client_id = ? AND timestamp >= ?",
                (client_id, window_start),
            )
            row = cursor.fetchone()
            current_count = row["count"] if row else 0

            if current_count >= self.max_requests:
                conn.commit()
                return False, 0

            conn.execute(
                "INSERT INTO request_logs (client_id, timestamp) VALUES (?, ?)",
                (client_id, now),
            )
            conn.commit()

        remaining = max(0, self.max_requests - current_count - 1)
        return True, remaining