"""Stage 2: repository ingestion (URL validation, GitHub fetch, filters, store, API).

All GitHub traffic is mocked; these tests never touch the network.
"""

from __future__ import annotations

import io
import stat
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingest.errors import IngestError
from app.ingest.filters import IngestLimits
from app.ingest.github_source import fetch_repository, parse_repository, validate_ref
from app.ingest.service import extract_files, ingest_repository
from app.ingest.service_types import FetchedRepo, RepoMetadata
from app.ingest.store import RepoStore
from app.main import create_app

SHA = "a" * 40
TOKEN = "test-token-value"


def make_zip(entries: dict[str, bytes | str], symlinks: tuple[str, ...] = ()) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for name in symlinks:
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "target")
    return buf.getvalue()


def sample_zip() -> bytes:
    return make_zip(
        {
            "acme-demo-aaaaaaa/README.md": "# Demo\r\nhello\r\n",
            "acme-demo-aaaaaaa/src/app.py": "def main():\n    return 1\n",
            "acme-demo-aaaaaaa/Dockerfile": "FROM python:3.11\n",
            "acme-demo-aaaaaaa/logo.png": b"\x89PNG\r\n\x1a\n\x00\x00",
            "acme-demo-aaaaaaa/data.bin": b"abc\x00def",
            "acme-demo-aaaaaaa/node_modules/x/index.js": "module.exports = 1\n",
            "acme-demo-aaaaaaa/package-lock.json": "{}",
            "acme-demo-aaaaaaa/web/app.min.js": "var a=1;",
            "acme-demo-aaaaaaa/empty.txt": "   \n",
            "acme-demo-aaaaaaa/latin1.txt": b"caf\xe9",
            "acme-demo-aaaaaaa/../escape.txt": "nope",
        },
        symlinks=("acme-demo-aaaaaaa/link.py",),
    )


def meta(name: str = "Acme/Demo", gid: int = 42) -> RepoMetadata:
    return RepoMetadata(
        full_name=name,
        github_id=gid,
        default_branch="main",
        description="A demo repo",
        html_url=f"https://github.com/{name}",
        primary_language="Python",
        size_kb=12,
    )


def fake_fetch(
    sha: str,
    entries: dict[str, bytes | str] | None = None,
    name: str = "Acme/Demo",
    gid: int = 42,
) -> Callable[..., FetchedRepo]:
    data = make_zip(entries) if entries is not None else sample_zip()
    return lambda slug, ref, token, limits: FetchedRepo(
        commit_sha=sha, metadata=meta(name, gid), archive=io.BytesIO(data)
    )


# ---------------------------------------------------------------- filtering / extraction


def test_extract_files_keeps_text_and_explains_every_skip() -> None:
    files, skipped, _dups = extract_files(sample_zip(), IngestLimits())
    kept = {f.path: f for f in files}
    assert set(kept) == {"README.md", "src/app.py", "Dockerfile"}
    assert kept["src/app.py"].language == "python"
    assert kept["Dockerfile"].language == "dockerfile"
    # CRLF normalised; line count unaffected
    assert kept["README.md"].content == "# Demo\nhello\n"
    assert kept["README.md"].line_count == 2
    reasons = {s.path: s.reason for s in skipped}
    assert reasons["logo.png"] == "binary_extension"
    assert reasons["data.bin"] == "binary_extension"
    assert reasons["node_modules/x/index.js"] == "excluded_directory"
    assert reasons["package-lock.json"] == "lockfile_or_os_file"
    assert reasons["web/app.min.js"] == "generated_or_minified"
    assert reasons["empty.txt"] == "empty"
    assert reasons["latin1.txt"] == "not_utf8"
    assert reasons["link.py"] == "symlink"
    assert any(s.reason == "unsafe_path" for s in skipped)


def test_binary_content_detected_without_binary_extension() -> None:
    files, skipped, _dups = extract_files(make_zip({"r/blob.dat": b"abc\x00def"}), IngestLimits())
    assert files == []
    assert skipped[0].reason == "binary_content"


def test_limits_enforced() -> None:
    data = make_zip({"r/a.py": "x" * 100, "r/b.py": "y = 1\n", "r/c.py": "z = 1\n"})
    files, skipped, _dups = extract_files(data, IngestLimits(max_file_bytes=50, max_files=1))
    assert [f.path for f in files] == ["b.py"]
    assert {s.path: s.reason for s in skipped} == {
        "a.py": "too_large",
        "c.py": "file_limit_reached",
    }
    for tight in (IngestLimits(max_total_bytes=10), IngestLimits(max_entries=2)):
        with pytest.raises(IngestError) as exc:
            extract_files(data, tight)
        assert exc.value.status_code == 413


def test_invalid_archive_rejected() -> None:
    with pytest.raises(IngestError) as exc:
        extract_files(b"not a zip", IngestLimits())
    assert exc.value.code == "INVALID_ARCHIVE"


def test_unreadable_entry_is_skipped_not_fatal() -> None:
    data = bytearray(make_zip({"r/good.py": "x = 1\n", "r/bad.py": "y = " + "2" * 400 + "\n"}))
    # Corrupt the compressed payload that follows bad.py's local header.
    start = data.find(b"bad.py") + len("bad.py")
    for i in range(start, start + 8):
        data[i] ^= 0xFF
    files, skipped, _dups = extract_files(bytes(data), IngestLimits())
    assert [f.path for f in files] == ["good.py"]
    assert [(s.path, s.reason) for s in skipped] == [("bad.py", "read_error")]


# ---------------------------------------------------------------- URL validation


def test_parse_repository_and_ref_validation() -> None:
    assert parse_repository("acme/demo") == "acme/demo"
    assert parse_repository("https://github.com/acme/demo.git") == "acme/demo"
    for bad in ("https://evil.com/acme/demo", "acme", "acme/..", "-bad/x", "a/b/c"):
        with pytest.raises(IngestError) as exc:
            parse_repository(bad)
        assert exc.value.status_code == 400
    assert validate_ref(None) == "HEAD"
    assert validate_ref("feature/x-1.2") == "feature/x-1.2"
    for bad in ("a..b", "/abs", "x y", "a;b"):
        with pytest.raises(IngestError):
            validate_ref(bad)


# ---------------------------------------------------------------- store / identity


def test_store_isolation_and_idempotent_reingest(tmp_path: Path) -> None:
    store = RepoStore(tmp_path / "repos.db")
    one = ingest_repository(
        "acme/one", None, store, fetch=fake_fetch("1" * 40, {"r/a.py": "a = 1\n"}, "acme/one", 1)
    )
    two = ingest_repository(
        "acme/two", None, store, fetch=fake_fetch("2" * 40, {"r/b.py": "b = 2\n"}, "acme/two", 2)
    )
    assert one.created and two.created and one.repo_id != two.repo_id
    assert [f["path"] for f in store.list_files(one.repo_id)] == ["a.py"]
    assert [f["path"] for f in store.list_files(two.repo_id)] == ["b.py"]
    assert store.get_file(one.repo_id, "b.py") is None

    again = ingest_repository(
        "acme/one", None, store, fetch=fake_fetch("1" * 40, {"r/a.py": "a = 1\n"}, "acme/one", 1)
    )
    assert again.repo_id == one.repo_id and again.created is False
    assert len(store.list_repos()) == 2
    assert len(store.list_files(one.repo_id)) == 1

    new = ingest_repository(
        "acme/one", None, store, fetch=fake_fetch("3" * 40, {"r/a.py": "a = 2\n"}, "acme/one", 1)
    )
    assert new.repo_id not in (one.repo_id, two.repo_id)


def test_identity_uses_canonical_github_name(tmp_path: Path) -> None:
    store = RepoStore(tmp_path / "repos.db")
    first = ingest_repository("acme/demo", None, store, fetch=fake_fetch(SHA))
    second = ingest_repository("ACME/DEMO", None, store, fetch=fake_fetch(SHA))
    assert first.repository == "Acme/Demo" == second.repository
    assert first.repo_id == second.repo_id and second.created is False
    assert first.github_repo_id == 42 and first.default_branch == "main"
    stored = store.get_repo(first.repo_id)
    assert stored is not None
    assert stored["slug"] == "Acme/Demo" and stored["description"] == "A demo repo"
    assert stored["is_private"] == 0


def test_partial_failure_surfaces_warning(tmp_path: Path) -> None:
    store = RepoStore(tmp_path / "repos.db")
    summary = ingest_repository(
        "acme/demo",
        None,
        store,
        limits=IngestLimits(max_files=1),
        fetch=fake_fetch(SHA, {"r/a.py": "a=1\n", "r/b.py": "b=1\n"}),
    )
    assert summary.file_count == 1
    assert any("File limit reached" in w for w in summary.warnings)


# ---------------------------------------------------------------- GitHub fetch (mocked)


def _github_handler(zip_bytes: bytes, seen: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        assert request.headers.get("authorization") in (None, f"Bearer {TOKEN}")
        if request.url.path == "/repos/acme/demo":
            return httpx.Response(
                200,
                json={
                    "id": 42,
                    "full_name": "Acme/Demo",
                    "default_branch": "main",
                    "description": "d" * 900,
                    "html_url": "https://github.com/Acme/Demo",
                    "language": "Python",
                    "size": 7,
                    "private": False,
                    "fork": True,
                },
            )
        if request.url.path.endswith("/commits/HEAD"):
            return httpx.Response(200, text=SHA)
        if request.url.path.endswith(f"/zipball/{SHA}"):
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404)

    return handler


def test_fetch_repository_with_mock_transport() -> None:
    zip_bytes = sample_zip()
    seen: list[str] = []
    client = httpx.Client(transport=httpx.MockTransport(_github_handler(zip_bytes, seen)))
    fetched = fetch_repository("acme/demo", None, TOKEN, IngestLimits(), client=client)
    try:
        assert fetched.commit_sha == SHA
        assert fetched.archive.read() == zip_bytes
        m = fetched.metadata
        assert (m.full_name, m.github_id, m.is_fork, m.primary_language) == (
            "Acme/Demo",
            42,
            True,
            "Python",
        )
        assert len(m.description or "") == 500  # untrusted text is truncated
    finally:
        fetched.archive.close()
    assert seen == [
        "/repos/acme/demo",
        "/repos/acme/demo/commits/HEAD",
        f"/repos/acme/demo/zipball/{SHA}",
    ]


@pytest.mark.parametrize(
    ("status", "headers", "code", "http_status"),
    [
        (404, {}, "REPOSITORY_NOT_FOUND", 404),
        (401, {}, "GITHUB_AUTH_FAILED", 502),
        (
            403,
            {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1900000000"},
            "GITHUB_RATE_LIMITED",
            429,
        ),
        (429, {}, "GITHUB_RATE_LIMITED", 429),
        (403, {}, "REPOSITORY_ACCESS_DENIED", 403),
        (500, {}, "GITHUB_ERROR", 502),
    ],
)
def test_github_errors_are_specific(
    status: int, headers: dict[str, str], code: str, http_status: int
) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(status, headers=headers))
    with pytest.raises(IngestError) as exc:
        fetch_repository(
            "acme/demo", None, TOKEN, IngestLimits(), client=httpx.Client(transport=transport)
        )
    assert exc.value.code == code and exc.value.status_code == http_status
    assert TOKEN not in exc.value.message and TOKEN not in str(exc.value.details)
    if "x-ratelimit-reset" in headers:
        assert "reset_at" in exc.value.details


def test_empty_repo_bad_ref_and_network_failure() -> None:
    def handler_for(commit_status: int) -> Callable[[httpx.Request], httpx.Response]:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/repos/acme/demo":
                return httpx.Response(200, json={"full_name": "acme/demo"})
            return httpx.Response(commit_status)

        return handler

    for status, code in ((409, "REPOSITORY_EMPTY"), (422, "REF_NOT_FOUND")):
        client = httpx.Client(transport=httpx.MockTransport(handler_for(status)))
        with pytest.raises(IngestError) as exc:
            fetch_repository("acme/demo", "nope", None, IngestLimits(), client=client)
        assert exc.value.code == code

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(IngestError) as exc2:
        fetch_repository(
            "acme/demo",
            None,
            None,
            IngestLimits(),
            client=httpx.Client(transport=httpx.MockTransport(boom)),
        )
    assert exc2.value.code == "GITHUB_UNREACHABLE"


def test_download_size_limit_enforced() -> None:
    client = httpx.Client(transport=httpx.MockTransport(_github_handler(sample_zip(), [])))
    with pytest.raises(IngestError) as exc:
        fetch_repository("acme/demo", None, None, IngestLimits(max_zip_bytes=10), client=client)
    assert exc.value.status_code == 413


# ---------------------------------------------------------------- API


def test_ingest_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(APP_ENV="test", DATA_DIR=tmp_path, SQLITE_DB_PATH=tmp_path / "t.db")
    client = TestClient(create_app(settings_override=settings))
    monkeypatch.setattr(
        "app.ingest.service.fetch_repository",
        lambda slug, ref, token, limits: FetchedRepo(SHA, meta(), io.BytesIO(sample_zip())),
    )

    resp = client.post("/api/v1/repos/ingest", json={"repository": "acme/demo"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["file_count"] == 3 and body["created"] is True
    assert body["repository"] == "Acme/Demo" and body["default_branch"] == "main"
    assert body["skipped_by_reason"]["binary_extension"] == 2
    assert body["languages"]["python"] == 1

    listing = client.get("/api/v1/repos").json()["items"]
    assert [r["slug"] for r in listing] == ["Acme/Demo"]

    files = client.get(f"/api/v1/repos/{body['repo_id']}/files").json()
    assert {f["path"] for f in files["files"]} == {"README.md", "src/app.py", "Dockerfile"}
    assert "content" not in files["files"][0]
    assert files["skipped"]

    assert client.get("/api/v1/repos/999/files").status_code == 404
    bad = client.post("/api/v1/repos/ingest", json={"repository": "https://evil.com/a/b"})
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "INVALID_REPOSITORY"


def test_ingest_api_reports_github_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(APP_ENV="test", DATA_DIR=tmp_path, SQLITE_DB_PATH=tmp_path / "t.db")
    client = TestClient(create_app(settings_override=settings))

    def limited(*args: object, **kwargs: object) -> FetchedRepo:
        raise IngestError("rate limited", code="GITHUB_RATE_LIMITED", status_code=429)

    monkeypatch.setattr("app.ingest.service.fetch_repository", limited)
    resp = client.post("/api/v1/repos/ingest", json={"repository": "acme/demo"})
    assert resp.status_code == 429
    assert resp.json()["error"]["code"] == "GITHUB_RATE_LIMITED"
