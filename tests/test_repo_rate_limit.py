"""The expensive repository routes share one per-client allowance."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

KEY = "test-api-key"
ROUTES = [
    ("process", None),
    ("index", None),
    ("search", {"query": "q", "mode": "semantic"}),
    ("ask", {"question": "q"}),
    ("learn", None),
]


def make_client(tmp_path: Path, limit: int) -> TestClient:
    settings = Settings(
        APP_ENV="test", INGEST_API_KEY=KEY, DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "app.db", REPO_RATE_LIMIT=limit, GEMINI_API_KEY="",
    )
    return TestClient(create_app(settings_override=settings))


@pytest.mark.parametrize(("route", "body"), ROUTES)
def test_each_expensive_route_returns_429(
    tmp_path: Path, route: str, body: dict[str, str] | None
) -> None:
    client = make_client(tmp_path, limit=2)
    url, headers = f"/api/v1/repos/999/{route}", {"X-API-Key": KEY}
    for _ in range(2):
        assert client.post(url, json=body, headers=headers).status_code == 404
    limited = client.post(url, json=body, headers=headers)
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "REPO_RATE_LIMITED"


def test_allowance_is_shared_and_other_routes_are_unaffected(tmp_path: Path) -> None:
    client = make_client(tmp_path, limit=1)
    headers = {"X-API-Key": KEY}
    assert client.post("/api/v1/repos/999/process", headers=headers).status_code == 404
    assert client.post("/api/v1/repos/999/learn", headers=headers).status_code == 429
    assert client.get("/api/v1/repos", headers=headers).status_code == 200


def test_search_shares_the_allowance_in_every_mode(tmp_path: Path) -> None:
    client = make_client(tmp_path, limit=3)
    headers, url = {"X-API-Key": KEY}, "/api/v1/repos/999/search"
    for mode in ("lexical", "hybrid"):
        assert client.post(url, json={"query": "q", "mode": mode}, headers=headers).status_code == 404
    assert client.post("/api/v1/repos/999/ask", json={"question": "q"}, headers=headers).status_code == 404
    limited = client.post(url, json={"query": "q", "mode": "lexical"}, headers=headers)
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "REPO_RATE_LIMITED"


def test_unauthenticated_requests_use_no_allowance(tmp_path: Path) -> None:
    client = make_client(tmp_path, limit=1)
    for _ in range(3):
        assert client.post("/api/v1/repos/999/process").status_code == 401
    allowed = client.post("/api/v1/repos/999/process", headers={"X-API-Key": KEY})
    assert allowed.status_code == 404
