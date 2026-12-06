"""Graph, investigation and diagnosis routes require the API key; graph depth is bounded."""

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

LOG = "npm ERR! Cannot find module 'left-pad'\nError: Process completed with exit code 1."
# These can spend GEMINI_API_KEY quota or write investigation history.
QUOTA_ROUTES = [
    ("/diagnose", {"log": LOG}),
    ("/api/v1/diagnose", {"log": LOG}),
    ("/api/v1/retrieval/inspect", {"log_text": LOG}),
    ("/api/v1/agent/investigate", {"log": LOG}),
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


@pytest.mark.parametrize(("url", "body"), QUOTA_ROUTES)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_quota_routes_reject_unauthenticated_requests(
    tmp_path: Path, url: str, body: dict[str, str], headers: dict[str, str]
) -> None:
    response = _client(tmp_path).post(url, json=body, headers=headers)
    assert response.status_code in (401, 403)


@pytest.mark.parametrize(("url", "body"), QUOTA_ROUTES)
def test_quota_routes_accept_the_configured_key(
    tmp_path: Path, url: str, body: dict[str, str]
) -> None:
    response = _client(tmp_path).post(url, json=body, headers={"X-API-Key": KEY})
    assert response.status_code == 200


def test_rejected_diagnosis_writes_no_history(tmp_path: Path) -> None:
    client = _client(tmp_path)
    for url in ("/diagnose", "/api/v1/diagnose"):
        assert client.post(url, json={"log": LOG}).status_code == 401
    history = client.get("/api/v1/investigations", headers={"X-API-Key": KEY})
    assert history.json()["items"] == []
    accepted = client.post("/api/v1/diagnose", json={"log": LOG}, headers={"X-API-Key": KEY})
    assert accepted.status_code == 200
    history = client.get("/api/v1/investigations", headers={"X-API-Key": KEY})
    assert len(history.json()["items"]) == 1


@pytest.mark.parametrize(("url", "body"), QUOTA_ROUTES)
def test_quota_routes_stay_open_without_a_configured_key(
    tmp_path: Path, url: str, body: dict[str, str]
) -> None:
    assert _client(tmp_path, key="", env="test").post(url, json=body).status_code == 200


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
