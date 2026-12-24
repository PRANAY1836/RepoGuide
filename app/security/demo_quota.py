"""Caps on Gemini-backed requests while PUBLIC_DEMO_MODE is on."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Literal

HOUR = 3_600
DAY = 86_400


class DemoQuota:
    """A sliding hourly cap per client and one cap per UTC day shared by everyone.

    It has its own table: SQLiteRateLimiter prunes ``request_logs`` for every client by its own
    15-minute window, which would erase this class's hourly and daily history.
    """

    def __init__(self, db_path: Path, *, hourly_per_client: int, daily_total: int) -> None:
        self.db_path = db_path
        self.hourly_per_client = hourly_per_client
        self.daily_total = daily_total
        with closing(self._connect()) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS demo_llm_requests "
                "(client_id TEXT NOT NULL, timestamp REAL NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), isolation_level=None)

    def spend(self, client_id: str) -> Literal["daily", "hourly"] | None:
        """Record one request, or return the cap that refuses it. Refusals are not counted."""
        now = time.time()
        midnight = now - now % DAY  # Unix time has no leap seconds, so this is 00:00 UTC
        hour_ago = now - HOUR
        with closing(self._connect()) as conn:
            # Takes the write lock before counting, so parallel requests cannot pass together.
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM demo_llm_requests WHERE timestamp < ?", (min(midnight, hour_ago),)
            )
            today, this_hour = conn.execute(
                "SELECT COALESCE(SUM(timestamp >= ?), 0),"
                " COALESCE(SUM(client_id = ? AND timestamp > ?), 0) FROM demo_llm_requests",
                (midnight, client_id, hour_ago),
            ).fetchone()
            refused: Literal["daily", "hourly"] | None = None
            if today >= self.daily_total:
                refused = "daily"
            elif this_hour >= self.hourly_per_client:
                refused = "hourly"
            else:
                conn.execute("INSERT INTO demo_llm_requests VALUES (?, ?)", (client_id, now))
            conn.execute("COMMIT")
        return refused
