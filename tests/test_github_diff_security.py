"""NEW-1: GET /api/v1/github/diff must not let callers steer a token-bearing request."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.github.client import GitHubClient
from app.main import create_app

TOKEN = "dummy-server-token-value"
KEY = "test-api-key"
SHA = "0123456789abcdef0123456789abcdef01234567"
URL = "/api/v1/github/diff"

Handler = Callable[[httpx.Request], httpx.Response]


def _mock_github(monkeypatch: pytest.MonkeyPatch, handler: Handler | None = None) -> list[httpx.Request]:
    """Route every GitHubClient request into a mock and return the list of requests seen."""
    seen: list[httpx.Request] = []
    real_client = httpx.Client

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request) if handler else httpx.Response(200, text="diff --git a b")

    monkeypatch.setattr(
        "app.github.client.httpx.Client",
        # TestClient subclasses the original class already, so only new clients are affected.
        lambda **kwargs: real_client(transport=httpx.MockTransport(record), **kwargs),
    )
    return seen


def _client(tmp_path: Path, **overrides: object) -> TestClient:
    values: dict[str, object] = {
        "APP_ENV": "test",
        "DATA_DIR": tmp_path,
        "SQLITE_DB_PATH": tmp_path / "t.db",
        "GITHUB_TOKEN": TOKEN,
        "INGEST_RATE_LIMIT": 1000,
        **overrides,
    }
    return TestClient(create_app(settings_override=Settings(**values)))  # type: ignore[arg-type]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_unauthenticated_request_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    seen = _mock_github(monkeypatch)
    client = _client(tmp_path, INGEST_API_KEY=KEY)
    resp = client.get(URL, params={"repo": "o/r", "commit": SHA}, headers=headers)
    assert resp.status_code == 401
    assert seen == []


BAD_COMMITS = [
    "../../../../user",
    "..%2F..",
    "%2e%2e%2fuser",
    "main/../user",
    "..\\..\\user",
    f"{SHA}?per_page=1",
    f"{SHA}#frag",
    f"{SHA}&x=1",
    f"{SHA}/..",
    f"{SHA}\n",
    f" {SHA}",
    "abc 1234",
    "abc1234\x00",
    "main",
    "HEAD",
    "abc123",  # too short
    "a" * 41,
    "",
]


@pytest.mark.parametrize("commit", BAD_COMMITS)
def test_bad_commit_rejected_before_any_http_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: str
) -> None:
    seen = _mock_github(monkeypatch)
    resp = _client(tmp_path).get(URL, params={"repo": "o/r", "commit": commit})
    assert resp.status_code == 400
    assert seen == []


@pytest.mark.parametrize("raw", ["..%2F..%2F..%2Fuser", "..%252F..", "abc1234%3Fx%3D1"])
def test_encoded_payload_in_raw_query_string_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    seen = _mock_github(monkeypatch)
    resp = _client(tmp_path).get(f"{URL}?repo=o/r&commit={raw}")
    assert resp.status_code == 400
    assert seen == []


BAD_REPOS = [
    "",
    "owner",
    "o/r/extra",
    "o//r",
    "/o/r",
    "o/r/",
    "../user",
    "o/..",
    "o/.",
    "o/r?x=1",
    "o/r#x",
    "o/r%2F..",
    "o\\r",
    "o/r\n",
    " o/r",
    "-o/r",
    "https://github.com/o/r",
    "https://evil.example/o/r",
    "invalid-host.com/bad/repo",
]


@pytest.mark.parametrize("repo", BAD_REPOS)
def test_bad_repo_rejected_before_any_http_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo: str
) -> None:
    seen = _mock_github(monkeypatch)
    resp = _client(tmp_path).get(URL, params={"repo": repo, "commit": SHA})
    assert resp.status_code == 400
    assert seen == []


def test_missing_parameters_are_422(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock_github(monkeypatch)
    assert _client(tmp_path).get(URL).status_code == 422
    assert seen == []


@pytest.mark.parametrize("commit", [SHA, SHA[:7], SHA.upper()])
def test_valid_request_hits_only_the_commit_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: str
) -> None:
    seen = _mock_github(monkeypatch)
    client = _client(tmp_path, INGEST_API_KEY=KEY)
    resp = client.get(
        URL, params={"repo": "Acme/demo.py", "commit": commit}, headers={"X-API-Key": KEY}
    )
    assert resp.status_code == 200
    assert resp.json()["diff"] == "diff --git a b"
    assert [str(r.url) for r in seen] == [
        f"https://api.github.com/repos/Acme/demo.py/commits/{commit}"
    ]
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert TOKEN not in resp.text


def test_redirects_are_not_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock_github(
        monkeypatch,
        lambda r: httpx.Response(301, headers={"location": "https://api.github.com/user"}),
    )
    resp = _client(tmp_path).get(URL, params={"repo": "o/r", "commit": SHA})
    assert resp.status_code == 200
    assert "HTTP 301" in resp.json()["diff"]
    assert len(seen) == 1


def test_transport_errors_never_expose_the_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError(f"Illegal header value b'Bearer {TOKEN}'")

    _mock_github(monkeypatch, fail)
    with caplog.at_level(logging.WARNING, logger="app.github.client"):
        result = GitHubClient(token=TOKEN).fetch_commit_diff("o/r", SHA)
    assert "LocalProtocolError" in caplog.text
    assert TOKEN not in caplog.text and TOKEN not in result


def test_diff_endpoint_is_rate_limited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock_github(monkeypatch)
    client = _client(tmp_path, INGEST_RATE_LIMIT=2)
    params = {"repo": "o/r", "commit": SHA}
    assert [client.get(URL, params=params).status_code for _ in range(3)] == [200, 200, 429]
    assert len(seen) == 2
