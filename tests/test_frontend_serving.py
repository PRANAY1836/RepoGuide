"""The built React UI is served at "/" without ever shadowing an API route."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

INDEX = "<!doctype html><title>RepoGuide UI</title><div id=root></div>"
SCRIPT = "console.log('repoguide bundle')"
SECRET = "outside-dist-secret"


def make_client(tmp_path: Path, dist: Path | None, key: str = "") -> TestClient:
    settings = Settings(
        APP_ENV="test", INGEST_API_KEY=key, DATA_DIR=tmp_path / "data",
        SQLITE_DB_PATH=tmp_path / "data" / "app.db",
        FRONTEND_DIST_DIR=dist or tmp_path / "missing-dist",
    )
    return TestClient(create_app(settings_override=settings))


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text(INDEX, encoding="utf-8")
    (root / "assets" / "index-abc123.js").write_text(SCRIPT, encoding="utf-8")
    (root / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text(SECRET, encoding="utf-8")
    return root


def is_json_404(response) -> bool:  # type: ignore[no-untyped-def]
    return response.status_code == 404 and response.headers["content-type"].startswith(
        "application/json"
    )


def test_index_is_served_at_root_and_api_404s_stay_json(tmp_path: Path, dist: Path) -> None:
    client = make_client(tmp_path, dist)
    root = client.get("/")
    assert root.status_code == 200 and root.text == INDEX
    assert root.headers["content-type"].startswith("text/html")
    assert root.headers["cache-control"] == "no-cache"
    assert root.headers["x-frame-options"] == "DENY"  # security headers still apply

    missing = client.get("/api/v1/nonexistent")
    assert is_json_404(missing) and missing.json() == {"detail": "Not Found"}


def test_assets_and_spa_fallback(tmp_path: Path, dist: Path) -> None:
    client = make_client(tmp_path, dist)
    script = client.get("/assets/index-abc123.js")
    assert script.status_code == 200 and script.text == SCRIPT
    assert client.get("/favicon.svg").text == "<svg/>"
    for path in ("/chat", "/repos/3/learning", "/settings/"):
        assert client.get(path).text == INDEX
    for path in ("/assets/missing.js", "/missing.js", "/old/logo.png"):
        assert client.get(path).status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "/api", "/api/", "/api/v1/nonexistent", "/API/v1/x", "/api/v1/repos/1/unknown",
        "/health/extra", "/ready/x", "/diagnose", "/diagnose/x", "/docs/x", "/redoc/x",
        "/openapi.json/x", "/assets", "/assets/",
    ],
)
def test_reserved_paths_never_get_the_ui(tmp_path: Path, dist: Path, path: str) -> None:
    response = make_client(tmp_path, dist).get(path)
    assert response.status_code in (404, 405) and INDEX not in response.text
    assert response.headers["content-type"].startswith("application/json")


def test_api_routes_are_unchanged(tmp_path: Path, dist: Path) -> None:
    client = make_client(tmp_path, dist, key="k")
    assert client.get("/health").json()["service"] == "repoguide"
    assert client.get("/ready").headers["content-type"].startswith("application/json")
    assert "swagger" in client.get("/docs").text.lower()
    schema = client.get("/openapi.json").json()
    assert "/" not in schema["paths"] and "/{full_path}" not in schema["paths"]
    assert client.get("/api/v1/repos").status_code == 401  # auth still runs before anything
    assert client.post("/diagnose", json={"log": "x"}).status_code == 401
    assert client.post("/chat", json={}).status_code == 405  # the fallback is GET-only


@pytest.mark.parametrize(
    "path",
    ["/../secret.txt", "/%2e%2e/secret.txt", "/assets/..%2f..%2fsecret.txt",
     "/..%5csecret.txt", "/%00", "/C:%5cWindows%5cwin.ini", "//etc/passwd"],
)
def test_files_outside_dist_are_never_served(tmp_path: Path, dist: Path, path: str) -> None:
    response = make_client(tmp_path, dist).get(path)
    assert SECRET not in response.text
    assert response.status_code in (200, 400, 404) and response.status_code != 500
    if response.status_code == 200:
        assert response.text == INDEX


def test_app_starts_normally_without_a_build(tmp_path: Path) -> None:
    client = make_client(tmp_path, None)
    assert is_json_404(client.get("/"))
    assert is_json_404(client.get("/chat"))
    assert client.get("/health").status_code == 200
    assert not any(getattr(r, "path", "") == "/assets" for r in client.app.routes)


def test_dist_without_index_is_ignored(tmp_path: Path, dist: Path) -> None:
    (dist / "index.html").unlink()
    client = make_client(tmp_path, dist)
    assert is_json_404(client.get("/"))
    assert is_json_404(client.get("/assets/index-abc123.js"))
