"""Suite-wide isolation: no writes to ./data and no live network calls."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

# This must run before any test module imports ``app.main``, which builds a module-level
# app (and its SQLite files) at import time. Environment variables also override ``.env``,
# so a developer's real keys are never used by tests.
_TEST_DATA = Path(tempfile.mkdtemp(prefix="repoguide-tests-"))
atexit.register(shutil.rmtree, _TEST_DATA, ignore_errors=True)
os.environ.update(
    {
        "APP_ENV": "test",
        "DATA_DIR": str(_TEST_DATA),
        "SQLITE_DB_PATH": str(_TEST_DATA / "repoguide.db"),
        "GEMINI_API_KEY": "",
        "GITHUB_TOKEN": "",
        "INGEST_API_KEY": "",
        "PUBLIC_DEMO_MODE": "false",
        "DEMO_USE_GITHUB_TOKEN": "false",
        # A local `npm run build` must not change what the API tests see at "/".
        "FRONTEND_DIST_DIR": str(_TEST_DATA / "no-frontend-dist"),
    }
)


@pytest.fixture(autouse=True)
def _block_live_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail any test that tries to open a real HTTP connection.

    ``MockTransport`` and FastAPI's ``TestClient`` use their own transports and are unaffected.
    Attempts are recorded as well as raised, because application code may catch the error.
    """
    attempts: list[str] = []

    def refuse(_transport: object, request: httpx.Request) -> httpx.Response:
        attempts.append(f"{request.method} {request.url.host}")
        raise httpx.ConnectError("Live network is disabled in tests.", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    yield
    assert not attempts, f"Test attempted live network calls: {attempts}"
