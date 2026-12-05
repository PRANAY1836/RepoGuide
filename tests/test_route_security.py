"""Graph and investigation routes require the API key; graph traversal depth is bounded."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

KEY = "test-api-key"
ENTITY = {"id": "job-1", "entity_type": "Job", "name": "CI run"}
EDGE = {"source_id": "job-1", "target_id": "job-2", "relation": "precedes"}

PROTECTED = [
    ("POST", "/api/v1/graph/entity", ENTITY),
    ("POST", "/api/v1/graph/edge", EDGE),
    ("GET", "/api/v1/graph/traverse/job-1", None),
    ("GET", "/api/v1/investigations", None),
    ("GET", "/api/v1/investigations/inv_missing", None),
]


def _client(tmp_path: Path, key: str = KEY, env: str = "production") -> TestClient:
    settings = Settings(
        APP_ENV=env,  # type: ignore[arg-type]
        INGEST_API_KEY=key,
        DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "routes.db",
    )
    return TestClient(create_app(settings_override=settings))


@pytest.mark.parametrize(("method", "url", "body"), PROTECTED)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_route_rejects_unauthenticated_requests(
    tmp_path: Path, method: str, url: str, body: dict[str, str] | None, headers: dict[str, str]
) -> None:
    response = _client(tmp_path).request(method, url, json=body, headers=headers)
    assert response.status_code == 401


@pytest.mark.parametrize(("method", "url", "body"), PROTECTED)
def test_route_accepts_the_configured_key(
    tmp_path: Path, method: str, url: str, body: dict[str, str] | None
) -> None:
    response = _client(tmp_path).request(method, url, json=body, headers={"X-API-Key": KEY})
    expected = 404 if url.endswith("inv_missing") else 200
    assert response.status_code == expected


def test_rejected_write_stores_nothing(tmp_path: Path) -> None:
    client = _client(tmp_path)
    client.post("/api/v1/graph/entity", json={**ENTITY, "id": "job-2"})
    client.post("/api/v1/graph/edge", json=EDGE)
    traversal = client.get("/api/v1/graph/traverse/job-1", headers={"X-API-Key": KEY})
    assert traversal.json()["traversal"] == []


@pytest.mark.parametrize("hops", ["0", "-1", "6", "100", "abc"])
def test_out_of_range_max_hops_is_422(tmp_path: Path, hops: str) -> None:
    client = _client(tmp_path, key="", env="test")
    assert client.get(f"/api/v1/graph/traverse/job-1?max_hops={hops}").status_code == 422


@pytest.mark.parametrize(("query", "expected"), [("", 2), ("?max_hops=1", 1), ("?max_hops=5", 5)])
def test_valid_max_hops_succeeds(tmp_path: Path, query: str, expected: int) -> None:
    client = _client(tmp_path, key="", env="test")
    response = client.get(f"/api/v1/graph/traverse/job-1{query}")
    assert response.status_code == 200
    assert response.json()["max_hops"] == expected


def test_health_reports_the_new_service_name(tmp_path: Path) -> None:
    assert _client(tmp_path).get("/health").json()["service"] == "repoguide"
