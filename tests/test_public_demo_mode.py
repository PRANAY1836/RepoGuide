"""PUBLIC_DEMO_MODE: keyless access within demo limits, with operator routes kept closed."""

from __future__ import annotations

import io
import sqlite3
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.ingest.errors import IngestError
from app.ingest.service_types import IngestedFile, RepoMetadata
from app.ingest.store import RepoStore
from app.security import demo_quota
from app.security.demo_quota import DAY, HOUR, DemoQuota
from app.security.rate_limiter import SQLiteRateLimiter

KEY = "test-api-key"
WITH_KEY = {"X-API-Key": KEY}
DIFF = "/api/v1/github/diff?repo=o/r&commit=0123456"
LOG = {"log": "npm ERR! Cannot find module 'left-pad'\nError: Process completed with exit code 1."}
NOON = 1_800_000_000 // DAY * DAY + DAY / 2  # 12:00 UTC on some day


def make_client(tmp_path: Path, **overrides: object) -> TestClient:
    values: dict[str, object] = {
        "APP_ENV": "production", "PUBLIC_DEMO_MODE": True, "INGEST_API_KEY": "",
        "DATA_DIR": tmp_path, "SQLITE_DB_PATH": tmp_path / "app.db", "GEMINI_API_KEY": "",
        "EMBEDDING_PROVIDER": "local", **overrides,
    }
    return TestClient(main.create_app(settings_override=Settings(**values)))  # type: ignore[arg-type]


def save_repo(tmp_path: Path) -> int:
    """Store one snapshot in the client's database and return its id."""
    files = [IngestedFile("a.py", None, 6, 1, "h", "x = 1\n")]
    repo_id, _ = RepoStore(tmp_path / "repos.db").save_snapshot(
        RepoMetadata(full_name="o/a"), "c" * 40, None, files, []
    )
    return repo_id


@pytest.fixture
def repo_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every repository id exists, so requests get past the 404 check to the demo quota."""
    monkeypatch.setattr(main.RepoStore, "get_repo", lambda _self, repo_id: {"repo_id": repo_id})


# ---------------------------------------------------------------- startup and status


@pytest.mark.parametrize("key", ["", "   "])
def test_production_without_demo_mode_still_requires_a_key(tmp_path: Path, key: str) -> None:
    with pytest.raises(RuntimeError, match="INGEST_API_KEY must be set"):
        make_client(tmp_path, PUBLIC_DEMO_MODE=False, INGEST_API_KEY=key)


def test_demo_mode_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PUBLIC_DEMO_MODE")
    monkeypatch.delenv("DEMO_USE_GITHUB_TOKEN")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.PUBLIC_DEMO_MODE is False
    assert settings.DEMO_USE_GITHUB_TOKEN is False
    assert (settings.DEMO_LLM_DAILY_LIMIT, settings.DEMO_LLM_HOURLY_LIMIT) == (100, 15)


@pytest.mark.parametrize("demo", [True, False])
def test_health_and_status_report_the_mode(tmp_path: Path, demo: bool) -> None:
    client = make_client(tmp_path, PUBLIC_DEMO_MODE=demo, INGEST_API_KEY=KEY)
    assert client.get("/health").json()["public_demo_mode"] is demo
    status = client.get("/api/v1/status").json()
    assert status["integrations"]["ingest_auth_required"] is not demo


# ---------------------------------------------------------------- access


@pytest.mark.parametrize("key", ["", KEY])
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "stale"}, WITH_KEY])
def test_repository_routes_need_no_key(
    tmp_path: Path, key: str, headers: dict[str, str]
) -> None:
    client = make_client(tmp_path, INGEST_API_KEY=key)
    assert client.get("/api/v1/repos", headers=headers).status_code == 200
    # Past authentication: the repository itself is what is missing.
    asked = client.post("/api/v1/repos/999/ask", json={"question": "q"}, headers=headers)
    assert asked.status_code == 404
    upload = client.post(
        "/api/v1/repos/upload", files={"file": ("a.zip", b"not a zip")}, headers=headers
    )
    assert upload.status_code not in (401, 403)


def test_keyless_requests_stay_refused_without_demo_mode(tmp_path: Path) -> None:
    client = make_client(tmp_path, PUBLIC_DEMO_MODE=False, INGEST_API_KEY=KEY)
    assert client.get("/api/v1/repos").status_code == 401
    assert client.post("/api/v1/repos/999/ask", json={"question": "q"}).status_code == 401
    assert client.post("/api/v1/repos/upload").status_code == 401


# ---------------------------------------------------------------- operator-only routes

# No key configured (whatever is sent), or one configured but missing or wrong.
VISITORS = [
    ("", {}), ("", {"X-API-Key": ""}), ("", WITH_KEY), (KEY, {}), (KEY, {"X-API-Key": "wrong"}),
]
ENTITY = {"id": "job-1", "entity_type": "Job", "name": "CI run"}
EDGE = {"source_id": "job-1", "target_id": "job-2", "relation": "precedes"}


@pytest.mark.parametrize(("key", "headers"), VISITORS)
def test_visitors_cannot_delete_repositories(
    tmp_path: Path, key: str, headers: dict[str, str]
) -> None:
    client = make_client(tmp_path, INGEST_API_KEY=key)
    repo_id = save_repo(tmp_path)
    assert client.delete(f"/api/v1/repos/{repo_id}", headers=headers).status_code == 403
    assert [r["repo_id"] for r in client.get("/api/v1/repos").json()["items"]] == [repo_id]


@pytest.mark.parametrize(("key", "headers"), VISITORS)
def test_visitors_cannot_read_diagnosis_history(
    tmp_path: Path, key: str, headers: dict[str, str]
) -> None:
    client = make_client(tmp_path, INGEST_API_KEY=key)
    saved = client.post("/diagnose", json=LOG, headers=headers)
    assert saved.status_code == 200  # visitors may diagnose, just not browse what others ran
    for path in ("", f"/{saved.json()['investigation_id']}", "/inv_missing"):
        response = client.get(f"/api/v1/investigations{path}", headers=headers)
        assert response.status_code == 403
        assert "left-pad" not in response.text


@pytest.mark.parametrize(("key", "headers"), VISITORS)
def test_visitors_cannot_write_to_the_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, headers: dict[str, str]
) -> None:
    writes: list[object] = []
    monkeypatch.setattr(main.GraphStore, "add_entity", lambda _self, item: writes.append(item))
    monkeypatch.setattr(main.GraphStore, "add_edge", lambda _self, item: writes.append(item))
    client = make_client(tmp_path, INGEST_API_KEY=key)
    for name, body in (("entity", ENTITY), ("edge", EDGE)):
        response = client.post(f"/api/v1/graph/{name}", json=body, headers=headers)
        assert response.status_code == 403
    assert writes == []


def test_operator_routes_work_with_the_key(tmp_path: Path) -> None:
    client = make_client(tmp_path, INGEST_API_KEY=KEY)
    repo_id = save_repo(tmp_path)
    saved = client.post("/diagnose", json=LOG).json()["investigation_id"]
    history = client.get("/api/v1/investigations", headers=WITH_KEY)
    assert len(history.json()["items"]) == 1
    assert client.get(f"/api/v1/investigations/{saved}", headers=WITH_KEY).status_code == 200
    for name, body in (("entity", ENTITY), ("edge", EDGE)):
        response = client.post(f"/api/v1/graph/{name}", json=body, headers=WITH_KEY)
        assert response.status_code == 200
    assert client.delete(f"/api/v1/repos/{repo_id}", headers=WITH_KEY).status_code == 200
    assert client.get("/api/v1/repos").json()["items"] == []


@pytest.mark.parametrize(("key", "headers"), VISITORS)
def test_github_diff_is_blocked_for_visitors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, headers: dict[str, str]
) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        main.GitHubClient, "fetch_commit_diff", lambda _self, *args: calls.append(args)
    )
    client = make_client(tmp_path, INGEST_API_KEY=key, GITHUB_TOKEN="server-token")
    assert client.get(DIFF, headers=headers).status_code == 403
    assert calls == []


def test_github_diff_still_works_with_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main.GitHubClient, "fetch_commit_diff", lambda *_args: "diff")
    client = make_client(tmp_path, INGEST_API_KEY=KEY)
    assert client.get(DIFF, headers=WITH_KEY).json()["diff"] == "diff"


@pytest.mark.parametrize(
    ("demo", "headers", "expected"),
    [(True, {}, None), (True, {"X-API-Key": "wrong"}, None), (True, WITH_KEY, "server-token"),
     (False, WITH_KEY, "server-token")],
)
def test_visitors_ingest_without_the_server_token_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, demo: bool, headers: dict[str, str],
    expected: str | None,
) -> None:
    tokens: list[str | None] = []

    def record(*_args: object, token: str | None, **_kwargs: object) -> None:
        tokens.append(token)
        raise IngestError("stop", code="STOP", status_code=418)

    monkeypatch.setattr(main, "ingest_repository", record)
    client = make_client(
        tmp_path, PUBLIC_DEMO_MODE=demo, INGEST_API_KEY=KEY, GITHUB_TOKEN="server-token"
    )
    body = {"repository": "https://github.com/o/r"}
    assert client.post("/api/v1/repos/ingest", json=body, headers=headers).status_code == 418
    assert tokens == [expected]


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> Callable[[dict[str, object]], list[httpx.Request]]:
    """Fake api.github.com serving one repository with the given metadata; records requests."""
    real_client = httpx.Client
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("o-r-ccccccc/a.py", "x = 1\n")

    def install(metadata: dict[str, object]) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def respond(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/repos/o/r":
                return httpx.Response(200, json={"full_name": "o/r", **metadata})
            if "/commits/" in request.url.path:
                return httpx.Response(200, text="c" * 40)
            return httpx.Response(200, content=archive.getvalue())

        monkeypatch.setattr(
            "app.ingest.github_source.httpx.Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
        )
        return seen

    return install


INGEST = {"repository": "https://github.com/o/r"}


@pytest.mark.parametrize(("opted_in", "auth"), [(True, "Bearer server-token"), (False, None)])
def test_visitors_can_ingest_public_repositories(
    tmp_path: Path, github: Callable[..., list[httpx.Request]], opted_in: bool, auth: str | None
) -> None:
    client = make_client(tmp_path, GITHUB_TOKEN="server-token", DEMO_USE_GITHUB_TOKEN=opted_in)
    seen = github({"private": False})
    response = client.post("/api/v1/repos/ingest", json=INGEST)
    assert response.status_code == 200
    assert response.json()["file_count"] == 1
    assert [r.headers.get("authorization") for r in seen] == [auth] * 3


@pytest.mark.parametrize("headers", [{}, WITH_KEY])
@pytest.mark.parametrize("metadata", [{"private": True}, {}, {"private": None}])
def test_private_repositories_are_refused_before_the_download(
    tmp_path: Path, github: Callable[..., list[httpx.Request]], metadata: dict[str, object],
    headers: dict[str, str],
) -> None:
    client = make_client(
        tmp_path, INGEST_API_KEY=KEY, GITHUB_TOKEN="server-token", DEMO_USE_GITHUB_TOKEN=True
    )
    seen = github(metadata)
    response = client.post("/api/v1/repos/ingest", json=INGEST, headers=headers)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "PRIVATE_REPOSITORY"
    assert [r.url.path for r in seen] == ["/repos/o/r"]  # no commit lookup, no archive
    assert client.get("/api/v1/repos").json()["items"] == []


def test_private_repositories_still_ingest_outside_demo_mode(
    tmp_path: Path, github: Callable[..., list[httpx.Request]]
) -> None:
    client = make_client(
        tmp_path, PUBLIC_DEMO_MODE=False, INGEST_API_KEY=KEY, GITHUB_TOKEN="server-token",
        DEMO_USE_GITHUB_TOKEN=True,
    )
    seen = github({"private": True})
    assert client.post("/api/v1/repos/ingest", json=INGEST).status_code == 401
    assert client.post("/api/v1/repos/ingest", json=INGEST, headers=WITH_KEY).status_code == 200
    assert len(seen) == 3


def test_the_token_opt_in_does_not_open_github_diff(tmp_path: Path) -> None:
    client = make_client(tmp_path, GITHUB_TOKEN="server-token", DEMO_USE_GITHUB_TOKEN=True)
    assert client.get(DIFF).status_code == 403


# ---------------------------------------------------------------- demo limits

LLM_ROUTES = [
    ("/api/v1/repos/1/index", None),
    ("/api/v1/repos/1/search", {"query": "q", "mode": "semantic"}),
    ("/api/v1/repos/1/ask", {"question": "q"}),
    ("/api/v1/repos/1/learn", None),
    ("/diagnose", LOG),
    ("/api/v1/diagnose", LOG),
]


@pytest.mark.usefixtures("repo_exists")
@pytest.mark.parametrize(("url", "body"), LLM_ROUTES)
def test_every_gemini_route_stops_at_the_daily_limit(
    tmp_path: Path, url: str, body: dict[str, str] | None
) -> None:
    client = make_client(tmp_path, DEMO_LLM_DAILY_LIMIT=1, INGEST_API_KEY=KEY)
    assert client.post("/diagnose", json=LOG).status_code == 200  # another route, same counter
    for headers in ({}, WITH_KEY):  # the cap is global, so the key does not lift it
        limited = client.post(url, json=body, headers=headers)
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "DEMO_DAILY_LIMIT_REACHED"
        assert "00:00 UTC" in limited.json()["error"]["message"]


def test_hourly_limit_is_per_client(tmp_path: Path) -> None:
    client = make_client(tmp_path, DEMO_LLM_HOURLY_LIMIT=2)
    codes = [client.post("/diagnose", json=LOG).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    limited = client.post("/api/v1/diagnose", json=LOG).json()["error"]
    assert limited["code"] == "DEMO_HOURLY_LIMIT_REACHED"
    other = TestClient(client.app, client=("203.0.113.9", 1))
    assert other.post("/diagnose", json=LOG).status_code == 200


def test_requests_that_reach_no_model_use_no_allowance(tmp_path: Path) -> None:
    client = make_client(tmp_path, DEMO_LLM_DAILY_LIMIT=1)
    assert client.post("/api/v1/repos/999/ask", json={"question": "q"}).status_code == 404
    assert client.post("/api/v1/repos/999/ask", json={}).status_code == 422
    client.get("/api/v1/repos")
    assert client.post("/diagnose", json=LOG).status_code == 200


@pytest.mark.usefixtures("repo_exists")
def test_lexical_search_is_not_an_ai_request(tmp_path: Path) -> None:
    client = make_client(tmp_path, DEMO_LLM_DAILY_LIMIT=1)
    client.post("/api/v1/repos/1/search", json={"query": "q", "mode": "lexical"})
    assert client.post("/diagnose", json=LOG).status_code == 200


def test_demo_limits_do_not_apply_outside_demo_mode(tmp_path: Path) -> None:
    client = make_client(
        tmp_path, PUBLIC_DEMO_MODE=False, INGEST_API_KEY=KEY, DEMO_LLM_DAILY_LIMIT=1
    )
    codes = [client.post("/diagnose", json=LOG, headers=WITH_KEY).status_code for _ in range(3)]
    assert codes == [200, 200, 200]


def test_existing_rate_limits_stay_active(tmp_path: Path) -> None:
    client = make_client(tmp_path, REPO_RATE_LIMIT=1, INGEST_RATE_LIMIT=1)
    codes = [client.post("/api/v1/repos/999/process").status_code for _ in range(2)]
    assert codes == [404, 429]
    upload = {"files": {"file": ("a.zip", b"not a zip")}}
    first, second = (client.post("/api/v1/repos/upload", **upload) for _ in range(2))
    assert first.status_code != 429
    assert second.json()["error"]["code"] == "INGEST_RATE_LIMITED"


# ---------------------------------------------------------------- quota windows


class Clock:
    now = NOON

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    fake = Clock()
    monkeypatch.setattr(demo_quota, "time", fake)
    yield fake


def quota(tmp_path: Path, hourly: int, daily: int) -> DemoQuota:
    return DemoQuota(tmp_path / "limits.db", hourly_per_client=hourly, daily_total=daily)


def test_hourly_window_slides(tmp_path: Path, clock: Clock) -> None:
    demo = quota(tmp_path, hourly=1, daily=100)
    assert demo.spend("a") is None
    clock.now += HOUR - 1
    assert demo.spend("a") == "hourly"
    clock.now += 1
    assert demo.spend("a") is None  # the refusal in between was not counted


def test_daily_count_survives_restarts_and_resets_at_utc_midnight(
    tmp_path: Path, clock: Clock
) -> None:
    assert quota(tmp_path, hourly=9, daily=2).spend("a") is None
    clock.now += 6 * HOUR
    assert quota(tmp_path, hourly=9, daily=2).spend("b") is None
    clock.now = NOON + DAY / 2 - 1
    assert quota(tmp_path, hourly=9, daily=2).spend("c") == "daily"
    clock.now += 1
    assert quota(tmp_path, hourly=9, daily=2).spend("c") is None


def test_hourly_window_spans_midnight(tmp_path: Path, clock: Clock) -> None:
    demo = quota(tmp_path, hourly=1, daily=100)
    clock.now = NOON + DAY / 2 - 60
    assert demo.spend("a") is None
    clock.now += 120
    assert demo.spend("a") == "hourly"


def test_the_15_minute_limiter_does_not_erase_demo_history(tmp_path: Path) -> None:
    demo = quota(tmp_path, hourly=1, daily=100)
    assert demo.spend("a") is None
    with sqlite3.connect(tmp_path / "limits.db") as conn:
        conn.execute("UPDATE demo_llm_requests SET timestamp = timestamp - 1800")
    conn.close()
    SQLiteRateLimiter(tmp_path / "limits.db", window_seconds=900).check_rate_limit("a")
    assert demo.spend("a") == "hourly"


def test_parallel_requests_cannot_exceed_the_limit(tmp_path: Path) -> None:
    demo = quota(tmp_path, hourly=100, daily=5)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(demo.spend, [f"client-{n}" for n in range(24)]))
    assert results.count(None) == 5
