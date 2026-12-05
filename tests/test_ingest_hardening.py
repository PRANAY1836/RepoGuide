"""Stage 2 hardening: regression tests for the post-commit audit findings (H1-H3, M1-M4)."""

from __future__ import annotations

import io
import random
import sqlite3
import struct
import threading
import warnings
import zipfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingest.errors import IngestError
from app.ingest.filters import IngestLimits, skip_reason_for_path
from app.ingest.github_source import fetch_repository
from app.ingest.service import extract_files, ingest_repository
from app.ingest.service_types import FetchedRepo, RepoMetadata
from app.ingest.store import RepoStore
from app.main import create_app

SHA = "a" * 40
TOKEN = "test-token-value"


def make_zip(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def meta() -> RepoMetadata:
    return RepoMetadata(full_name="Acme/Demo", github_id=42, default_branch="main")


def fetch_returning(data: bytes, sha: str = SHA) -> Callable[..., FetchedRepo]:
    return lambda slug, ref, token, limits: FetchedRepo(sha, meta(), io.BytesIO(data))


# ------------------------------------------------------------------ H1: concurrency


def test_concurrent_ingest_of_same_commit_is_serialised(tmp_path: Path) -> None:
    store = RepoStore(tmp_path / "repos.db")
    fetch = fetch_returning(make_zip({"r/a.py": "a = 1\n" * 500, "r/b.py": "b = 2\n" * 500}))
    outcomes: list[object] = []

    def run() -> None:
        try:
            outcomes.append(ingest_repository("acme/demo", None, store, fetch=fetch))
        except Exception as exc:  # noqa: BLE001 - asserted below
            outcomes.append(exc)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert all(not isinstance(o, Exception) for o in outcomes), outcomes
    assert sum(1 for o in outcomes if o.created) == 1  # type: ignore[union-attr]
    repos = store.list_repos()
    assert len(repos) == 1
    assert len(store.list_files(int(repos[0]["repo_id"]))) == 2  # type: ignore[call-overload]


# ------------------------------------------------------------------ H2: corrupt archives


def test_corrupt_central_directory_offsets_are_skipped_not_crashing() -> None:
    """The old ValueError ("negative seek value") case, now detected by an explicit bounds check."""
    raw = bytearray(make_zip({"r/a.py": "a = 1\n", "r/b.py": "b = 2\n"}))
    eocd = raw.rfind(b"PK\x05\x06")
    start_of_cd = struct.unpack("<I", raw[eocd + 16 : eocd + 20])[0]
    # Claim the central directory starts later than it does -> every local offset goes negative.
    raw[eocd + 16 : eocd + 20] = struct.pack("<I", start_of_cd + 100)
    files, skipped, _ = extract_files(bytes(raw), IngestLimits())
    assert files == []
    assert sorted((s.path, s.reason) for s in skipped) == [
        ("a.py", "read_error"),
        ("b.py", "read_error"),
    ]


def test_non_deflate_compression_is_skipped_without_reading() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("r/ok.py", "x = 1\n", compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("r/bz.py", "y = 2\n" * 100, compress_type=zipfile.ZIP_BZIP2)
        zf.writestr("r/lz.py", "z = 3\n" * 100, compress_type=zipfile.ZIP_LZMA)
    files, skipped, _ = extract_files(buf.getvalue(), IngestLimits())
    assert [f.path for f in files] == ["ok.py"]
    assert {(s.path, s.reason) for s in skipped} == {
        ("bz.py", "unsupported_compression"),
        ("lz.py", "unsupported_compression"),
    }


def test_io_error_while_reading_an_entry_is_not_silently_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disk/read failure must fail the ingest loudly instead of dropping the file."""
    data = make_zip({"r/a.py": "a = 1\n", "r/b.py": "b = 2\n"})
    original_open = zipfile.ZipFile.open

    def failing_open(self, name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if getattr(name, "filename", name) == "r/b.py":
            raise OSError(5, "Input/output error")
        return original_open(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", failing_open)
    with pytest.raises(IngestError) as exc:
        extract_files(data, IngestLimits())
    assert exc.value.code == "INGEST_IO_ERROR" and exc.value.status_code == 500


class FailingReadStream(io.BytesIO):
    """A seekable stream whose reads fail once armed, like a failing disk under the temp file."""

    armed = False

    def read(self, size: int | None = -1) -> bytes:
        if self.armed:
            raise OSError(5, "Input/output error")
        return super().read(size)


def test_underlying_stream_io_error_is_infrastructure_failure() -> None:
    stream = FailingReadStream(make_zip({"r/a.py": "a = 1\n"}))
    stream.armed = True
    with pytest.raises(IngestError) as exc:
        extract_files(stream, IngestLimits())
    assert exc.value.code == "INGEST_IO_ERROR"


def test_disk_full_while_spooling_download_is_infrastructure_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FullDisk:
        def write(self, _chunk: bytes) -> int:
            raise OSError(28, "No space left on device")

        def seek(self, *_args: object) -> int:
            return 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "app.ingest.github_source.tempfile.SpooledTemporaryFile", lambda **kw: FullDisk()
    )
    client = _no_network_client(_repo_handler(make_zip({"r/a.py": "x = 1\n"})))
    with pytest.raises(IngestError) as exc:
        fetch_repository("acme/demo", None, None, IngestLimits(), client=client)
    assert exc.value.code == "INGEST_IO_ERROR" and exc.value.status_code == 500


def test_io_error_through_api_is_a_500_not_a_partial_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(tmp_path)
    monkeypatch.setattr(
        "app.ingest.service.fetch_repository",
        lambda slug, ref, token, limits: FetchedRepo(
            SHA, meta(), FailingReadStreamArmed(make_zip({"r/a.py": "a = 1\n"}))
        ),
    )
    resp = client.post("/api/v1/repos/ingest", json={"repository": "acme/demo"})
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "INGEST_IO_ERROR"
    assert client.get("/api/v1/repos").json()["items"] == []  # nothing half-stored


class FailingReadStreamArmed(FailingReadStream):
    armed = True


def test_unsupported_zip_version_is_invalid_archive() -> None:
    raw = bytearray(make_zip({"r/a.py": "a = 1\n"}))
    cd = raw.find(b"PK\x01\x02")  # central directory header
    raw[cd + 6 : cd + 8] = struct.pack("<H", 235)  # "version needed" 23.5 -> NotImplementedError
    with pytest.raises(IngestError) as exc:
        extract_files(bytes(raw), IngestLimits())
    assert exc.value.code == "INVALID_ARCHIVE"


def test_corrupt_utf8_file_name_is_invalid_archive() -> None:
    """Found by a 15,000-run fuzz: a UnicodeDecodeError used to escape as a raw 500."""
    raw = bytearray(make_zip({"r/é.py": "a = 1\n"}))  # non-ASCII name sets the UTF-8 flag
    assert raw.count("é".encode()) == 2  # local header + central directory
    raw = bytearray(bytes(raw).replace("é".encode(), b"\xff\xfe"))
    with pytest.raises(IngestError) as exc:
        extract_files(bytes(raw), IngestLimits())
    assert exc.value.code == "INVALID_ARCHIVE"


def test_random_corruption_never_escapes_as_raw_exception() -> None:
    good = make_zip({"r/a.py": "x=1\n" * 50, "r/b.py": "y=2\n" * 50, "r/c.md": "# t\n"})
    rng = random.Random(1)  # same corruption pattern that crashed the pre-fix code
    for _ in range(300):
        blob = bytearray(good)
        blob[rng.randrange(len(blob))] ^= 0xFF
        try:
            extract_files(bytes(blob), IngestLimits())
        except IngestError:
            pass


def test_unsafe_entries_are_skipped() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in ("/abs/a.py", "toplevel.py", "r/ok.py"):
            zf.writestr(name, "x = 1\n")
    # Backslash names are not tested: zipfile itself converts them to '/' on Windows, and
    # normalize_archive_path rejects them on POSIX.
    files, skipped, _ = extract_files(buf.getvalue(), IngestLimits())
    assert [f.path for f in files] == ["ok.py"]
    assert len(skipped) == 2 and {s.reason for s in skipped} == {"unsafe_path"}


class TrackingBytesIO(io.BytesIO):
    closed_flag = False

    def close(self) -> None:
        TrackingBytesIO.closed_flag = True
        super().close()


def test_archive_closed_even_when_extraction_fails(tmp_path: Path) -> None:
    TrackingBytesIO.closed_flag = False
    with pytest.raises(IngestError):
        ingest_repository(
            "acme/demo",
            None,
            RepoStore(tmp_path / "x.db"),
            fetch=lambda s, r, t, lim: FetchedRepo(SHA, meta(), TrackingBytesIO(b"not a zip")),
        )
    assert TrackingBytesIO.closed_flag is True


# ------------------------------------------------------------------ M1: duplicate entries


def test_duplicate_archive_entries_keep_first_and_warn(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buf, "w") as zf:
        warnings.simplefilter("ignore")  # zipfile warns about duplicate names on write
        zf.writestr("r/x.py", "a = 1\n")
        zf.writestr("r/x.py", "a = 2\n")
        zf.writestr("r/pic.png", "1")
        zf.writestr("r/pic.png", "2")
    store = RepoStore(tmp_path / "repos.db")
    summary = ingest_repository("acme/demo", None, store, fetch=fetch_returning(buf.getvalue()))
    assert summary.file_count == 1 and summary.skipped_count == 1
    assert any("2 duplicate archive entries ignored" in w for w in summary.warnings)
    stored = store.get_file(summary.repo_id, "x.py")
    assert stored is not None and stored["content"] == "a = 1\n"


# ------------------------------------------------------------------ M2 / M3: GitHub responses


def _no_network_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_secondary_rate_limit_uses_retry_after() -> None:
    client = _no_network_client(lambda r: httpx.Response(403, headers={"retry-after": "60"}))
    with pytest.raises(IngestError) as exc:
        fetch_repository("acme/demo", None, None, IngestLimits(), client=client)
    assert exc.value.code == "GITHUB_RATE_LIMITED" and exc.value.status_code == 429
    assert exc.value.details["retry_after_seconds"] == 60


@pytest.mark.parametrize("body", [[], "text", 7])
def test_non_object_metadata_is_a_clean_error(body: object) -> None:
    client = _no_network_client(lambda r: httpx.Response(200, json=body))
    with pytest.raises(IngestError) as exc:
        fetch_repository("acme/demo", None, None, IngestLimits(), client=client)
    assert exc.value.code == "GITHUB_ERROR"


def _repo_handler(zip_bytes: bytes | None = None) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/acme/demo":
            return httpx.Response(200, json={"full_name": "Acme/Demo", "id": 1, "private": True})
        if request.url.path.endswith("/commits/HEAD"):
            return httpx.Response(200, text=SHA)
        if zip_bytes is None:
            return httpx.Response(200, content=iter([b"x" * 8, b"y" * 8]))  # chunked, no length
        return httpx.Response(200, content=zip_bytes)

    return handler


def test_stream_counter_enforces_limit_without_content_length() -> None:
    client = _no_network_client(_repo_handler(None))
    with pytest.raises(IngestError) as exc:
        fetch_repository("acme/demo", None, None, IngestLimits(max_zip_bytes=10), client=client)
    assert exc.value.code == "REPOSITORY_TOO_LARGE"


def test_token_not_forwarded_after_cross_host_redirect() -> None:
    seen: list[tuple[str, bool]] = []
    zip_bytes = make_zip({"r/a.py": "x = 1\n"})

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, "authorization" in request.headers))
        if request.url.host == "api.github.com" and "zipball" in request.url.path:
            return httpx.Response(302, headers={"location": "https://codeload.github.com/x"})
        if request.url.host == "codeload.github.com":
            return httpx.Response(200, content=zip_bytes)
        return _repo_handler(zip_bytes)(request)

    fetched = fetch_repository(
        "acme/demo", None, TOKEN, IngestLimits(), client=_no_network_client(handler)
    )
    fetched.archive.close()
    assert fetched.metadata.is_private is True
    assert ("codeload.github.com", False) in seen
    assert all(auth for host, auth in seen if host == "api.github.com")


def test_large_archive_spills_to_disk_and_extracts() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("r/a.py", "x = 1\n")
        zf.writestr("r/pad.bin", b"\x01" * (9 * 1024 * 1024))
    client = _no_network_client(_repo_handler(buf.getvalue()))
    fetched = fetch_repository("acme/demo", None, None, IngestLimits(), client=client)
    assert fetched.archive._rolled is True  # type: ignore[attr-defined]
    files, _, _ = extract_files(fetched.archive, IngestLimits())
    fetched.archive.close()
    assert [f.path for f in files] == ["a.py"]


# ------------------------------------------------------------------ M4: filtering


def test_build_like_directories_only_excluded_at_repo_root() -> None:
    for kept in (
        "src/build/utils.py",
        "tools/build/gen.py",
        "lib/env/config.py",
        "cmd/x/vendor/mod.go",
        "docs/out/index.md",
        "src/target/Foo.java",
        "web/index.js",
        "web/types.d.ts",
    ):
        assert skip_reason_for_path(kept) is None, kept
    for dropped in (
        "build/out.js",
        "Dist/bundle.py",
        "vendor/github.com/x/y.go",
        "env/lib/x.py",
        "pkg/node_modules/x/i.js",
        "a/__pycache__/m.py",
        "web/app.js.map",
        "web/types.d.ts.map",
        "flake.lock",
    ):
        assert skip_reason_for_path(dropped) is not None, dropped


# ------------------------------------------------------------------ archive size limits


def _zeros_zip(sizes: dict[str, int]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, size in sizes.items():
            zf.writestr(name, b"\x00" * size)
    return buf.getvalue()


def test_total_decompressed_limit_is_independent_of_compressed_size(tmp_path: Path) -> None:
    mb = 1024 * 1024
    data = _zeros_zip({f"r/f{i}.txt": 5 * mb for i in range(4)})  # 20 MB when inflated
    limits = IngestLimits(max_total_bytes=10 * mb)
    assert len(data) < 100_000  # a few KB on the wire ...
    assert len(data) < limits.max_zip_bytes  # ... far below the compressed-size limit
    with pytest.raises(IngestError) as exc:
        extract_files(data, limits)
    assert exc.value.code == "REPOSITORY_TOO_LARGE" and exc.value.status_code == 413

    store = RepoStore(tmp_path / "repos.db")
    with pytest.raises(IngestError):
        ingest_repository("acme/demo", None, store, limits=limits, fetch=fetch_returning(data))
    assert store.list_repos() == []  # nothing stored for a rejected archive

    # Under the default total limit the same data is accepted but never inflated: each file
    # exceeds the per-file cap and is skipped from its header alone.
    files, skipped, _ = extract_files(data, IngestLimits())
    assert files == [] and {s.reason for s in skipped} == {"too_large"}


def test_forged_size_header_cannot_inflate_past_the_declared_size() -> None:
    mb = 1024 * 1024
    raw = bytearray(_zeros_zip({"r/bomb.txt": 20 * mb, "r/ok.py": 0}))
    real = struct.pack("<I", 20 * mb)
    patched, i = 0, 0
    while (i := raw.find(real, i)) >= 0:
        raw[i : i + 4] = struct.pack("<I", 1000)  # declare 1 KB, payload still inflates to 20 MB
        patched, i = patched + 1, i + 4
    assert patched == 2  # local header + central directory
    files, skipped, _ = extract_files(bytes(raw), IngestLimits())
    assert files == []
    assert ("bomb.txt", "read_error") in {(s.path, s.reason) for s in skipped}


# ------------------------------------------------------------------ quota and cascade


@pytest.mark.parametrize(("limit", "existing", "workers"), [(2, 1, 6), (3, 0, 8)])
def test_quota_cannot_be_exceeded_by_competing_commits(
    tmp_path: Path, limit: int, existing: int, workers: int
) -> None:
    store = RepoStore(tmp_path / "repos.db")
    for i in range(existing):
        ingest_repository(
            "acme/demo",
            None,
            store,
            fetch=fetch_returning(make_zip({"r/a.py": f"a = {i}\n"}), f"{i:040x}"),
            max_snapshots=limit,
        )
    barrier = threading.Barrier(workers)
    results: list[object] = []

    def run(n: int) -> None:
        data = make_zip({"r/a.py": f"a = {n}\n"})
        barrier.wait()  # release every thread at once so they race for the free slot(s)
        try:
            results.append(
                ingest_repository(
                    "acme/demo",
                    None,
                    store,
                    fetch=fetch_returning(data, f"{100 + n:040x}"),
                    max_snapshots=limit,
                )
            )
        except Exception as exc:  # noqa: BLE001 - inspected below
            results.append(exc)

    threads = [threading.Thread(target=run, args=(n,)) for n in range(workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    errors = [r for r in results if isinstance(r, Exception)]
    assert all(isinstance(e, IngestError) for e in errors), errors
    assert {e.code for e in errors} <= {"SNAPSHOT_QUOTA_EXCEEDED"}  # type: ignore[attr-defined]
    assert len(results) - len(errors) == limit - existing
    assert len(store.list_repos()) == limit  # never exceeded


def _row_counts(db_path: Path, repo_id: int) -> tuple[int, int, int]:
    with closing(sqlite3.connect(str(db_path))) as conn:  # raw connection, no app code
        return tuple(  # type: ignore[return-value]
            conn.execute(f"SELECT COUNT(*) FROM {table} WHERE repo_id = ?", (repo_id,)).fetchone()[0]
            for table in ("repos", "repo_files", "repo_skipped")
        )


def test_delete_cascades_to_files_and_skipped_rows_in_the_database(tmp_path: Path) -> None:
    store = RepoStore(tmp_path / "repos.db")
    data = make_zip(
        {"r/a.py": "a = 1\n", "r/b.py": "b = 2\n", "r/logo.png": "x", "r/node_modules/m.js": "x"}
    )
    doomed = ingest_repository("acme/demo", None, store, fetch=fetch_returning(data, "1" * 40))
    kept = ingest_repository("acme/demo", None, store, fetch=fetch_returning(data, "2" * 40))
    assert _row_counts(store.db_path, doomed.repo_id) == (1, 2, 2)
    assert _row_counts(store.db_path, kept.repo_id) == (1, 2, 2)

    with closing(store._connect()) as conn:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1  # enforced per connection
    with closing(sqlite3.connect(str(store.db_path))) as conn:
        for table in ("repo_files", "repo_skipped"):  # schema declares the cascade
            fks = conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            assert [(fk[2], fk[6]) for fk in fks] == [("repos", "CASCADE")]

    assert store.delete_repo(doomed.repo_id) is True
    assert _row_counts(store.db_path, doomed.repo_id) == (0, 0, 0)  # no orphans left behind
    assert _row_counts(store.db_path, kept.repo_id) == (1, 2, 2)  # sibling snapshot untouched
    with closing(sqlite3.connect(str(store.db_path))) as conn:
        for table in ("repo_files", "repo_skipped"):
            orphans = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE repo_id NOT IN (SELECT repo_id FROM repos)"
            ).fetchone()[0]
            assert orphans == 0
    assert store.delete_repo(doomed.repo_id) is False


# ------------------------------------------------------------------ production configuration


def _settings(tmp_path: Path, env: str, key: str) -> Settings:
    return Settings(
        APP_ENV=env,  # type: ignore[arg-type]
        INGEST_API_KEY=key,
        DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "p.db",
    )


@pytest.mark.parametrize("key", ["", "   ", "\t\n"])
def test_production_refuses_to_start_without_a_real_api_key(tmp_path: Path, key: str) -> None:
    with pytest.raises(RuntimeError, match="INGEST_API_KEY"):
        create_app(settings_override=_settings(tmp_path, "production", key))
    assert list(tmp_path.iterdir()) == []  # failed before creating any database files


def test_production_starts_with_a_key_and_enforces_it(tmp_path: Path) -> None:
    client = TestClient(create_app(settings_override=_settings(tmp_path, "production", "prod-key")))
    assert client.get("/api/v1/repos").status_code == 401
    assert client.get("/api/v1/repos", headers={"X-API-Key": "prod-key"}).status_code == 200


@pytest.mark.parametrize("env", ["development", "test"])
def test_local_environments_may_run_without_a_key(tmp_path: Path, env: str) -> None:
    client = TestClient(create_app(settings_override=_settings(tmp_path, env, "")))
    assert client.get("/api/v1/repos").status_code == 200  # open by design for local use


# ------------------------------------------------------------------ H3: API protections


def _client(tmp_path: Path, **overrides: object) -> TestClient:
    settings = Settings(
        APP_ENV="test",
        DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "t.db",
        **overrides,  # type: ignore[arg-type]
    )
    return TestClient(create_app(settings_override=settings))


def _patch_fetch(monkeypatch: pytest.MonkeyPatch, sha: str = SHA) -> None:
    data = make_zip({"r/a.py": "a = 1\n"})
    monkeypatch.setattr(
        "app.ingest.service.fetch_repository",
        lambda slug, ref, token, limits: FetchedRepo(sha, meta(), io.BytesIO(data)),
    )


def test_api_key_required_when_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path, INGEST_API_KEY="s3cret-key")
    _patch_fetch(monkeypatch)
    body = {"repository": "acme/demo"}
    assert client.post("/api/v1/repos/ingest", json=body).status_code == 401
    wrong = {"X-API-Key": "wrong"}
    assert client.post("/api/v1/repos/ingest", json=body, headers=wrong).status_code == 401
    assert client.get("/api/v1/repos").status_code == 401
    assert client.get("/api/v1/repos/1/files").status_code == 401
    assert client.delete("/api/v1/repos/1").status_code == 401
    good = {"X-API-Key": "s3cret-key"}
    assert client.post("/api/v1/repos/ingest", json=body, headers=good).status_code == 200
    assert client.get("/api/v1/repos", headers=good).status_code == 200
    status = client.get("/api/v1/status")
    assert status.json()["integrations"]["ingest_auth_required"] is True
    assert "s3cret-key" not in status.text


def test_open_by_default_when_no_key_configured(tmp_path: Path) -> None:
    assert _client(tmp_path).get("/api/v1/repos").status_code == 200


def test_ingest_rate_limit_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path, INGEST_RATE_LIMIT=2)
    _patch_fetch(monkeypatch)
    body = {"repository": "acme/demo"}
    assert client.post("/api/v1/repos/ingest", json=body).status_code == 200
    assert client.post("/api/v1/repos/ingest", json=body).status_code == 200
    limited = client.post("/api/v1/repos/ingest", json=body)
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "INGEST_RATE_LIMITED"


def test_snapshot_quota_and_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path, INGEST_MAX_SNAPSHOTS=1)
    body = {"repository": "acme/demo"}
    _patch_fetch(monkeypatch, "1" * 40)
    first = client.post("/api/v1/repos/ingest", json=body)
    assert first.status_code == 200
    assert client.post("/api/v1/repos/ingest", json=body).status_code == 200  # refresh is free
    _patch_fetch(monkeypatch, "2" * 40)  # a new commit would exceed the quota
    over = client.post("/api/v1/repos/ingest", json=body)
    assert over.status_code == 507
    assert over.json()["error"]["code"] == "SNAPSHOT_QUOTA_EXCEEDED"
    assert len(client.get("/api/v1/repos").json()["items"]) == 1
    repo_id = first.json()["repo_id"]
    assert client.delete(f"/api/v1/repos/{repo_id}").status_code == 200
    assert client.delete(f"/api/v1/repos/{repo_id}").status_code == 404
    assert client.get(f"/api/v1/repos/{repo_id}/files").status_code == 404
    assert client.post("/api/v1/repos/ingest", json=body).status_code == 200

