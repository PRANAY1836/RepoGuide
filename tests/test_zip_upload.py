"""POST /api/v1/repos/upload: user zips go through the same hardened pipeline as GitHub."""

from __future__ import annotations

import hashlib
import io
import tempfile
import threading
import warnings
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingest.errors import IngestError
from app.ingest.filters import IngestLimits, common_top_folder
from app.ingest.service import ingest_repository, ingest_upload, upload_slug
from app.ingest.service_types import FetchedRepo, RepoMetadata
from app.ingest.store import RepoStore
from app.main import create_app

URL = "/api/v1/repos/upload"
KEY = "test-api-key"


def make_zip(entries: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def make_client(tmp_path: Path, **overrides: object) -> TestClient:
    values: dict[str, object] = {
        "APP_ENV": "test",
        "DATA_DIR": tmp_path,
        "SQLITE_DB_PATH": tmp_path / "t.db",
        "INGEST_RATE_LIMIT": 1000,
        **overrides,
    }
    return TestClient(create_app(settings_override=Settings(**values)))  # type: ignore[arg-type]


def upload(  # type: ignore[no-untyped-def]
    client: TestClient,
    data: bytes,
    filename: str = "demo.zip",
    repo_name: str | None = None,
    headers: dict[str, str] | None = None,
):
    return client.post(
        URL,
        files={"file": (filename, data, "application/zip")},
        data={"repo_name": repo_name} if repo_name is not None else {},
        headers=headers,
    )


def small_limits(monkeypatch: pytest.MonkeyPatch, **values: int) -> None:
    monkeypatch.setattr("app.main.IngestLimits", lambda: IngestLimits(**values))


def paths(client: TestClient, repo_id: int) -> list[str]:
    return [f["path"] for f in client.get(f"/api/v1/repos/{repo_id}/files").json()["files"]]


# ------------------------------------------------------------------ layouts and identity


def test_single_top_level_folder_is_stripped(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    data = make_zip({"myrepo-main/src/app.py": "x = 1\n", "myrepo-main/README.md": "# r\n"})
    body = upload(client, data, "myrepo-main.zip").json()
    assert body["repository"] == "upload/myrepo-main"
    assert body["commit_sha"] == hashlib.sha256(data).hexdigest()
    assert paths(client, body["repo_id"]) == ["README.md", "src/app.py"]


def test_root_level_files_are_kept(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    resp = upload(client, make_zip({"src/app.py": "x = 1\n", "README.md": "# r\n"}))
    assert resp.status_code == 200
    assert paths(client, resp.json()["repo_id"]) == ["README.md", "src/app.py"]


def test_macos_metadata_does_not_hide_the_wrapper_folder(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    data = make_zip({"proj/a.py": "x = 1\n", "__MACOSX/proj/._a.py": "junk"})
    body = upload(client, data).json()
    assert paths(client, body["repo_id"]) == ["a.py"]
    assert body["skipped_by_reason"] == {"excluded_directory": 1}


@pytest.mark.parametrize("folder", ["node_modules", ".git", "dist"])
def test_excluded_folder_is_not_treated_as_a_wrapper(folder: str) -> None:
    assert common_top_folder([f"{folder}/a.js"]) is None


def test_two_top_level_folders_are_kept() -> None:
    assert common_top_folder(["src/a.py", "tests/b.py"]) is None


@pytest.mark.parametrize(
    ("repo_name", "filename", "expected"),
    [
        ("My Repo!", "x.zip", "upload/My-Repo"),
        ("../../etc", "x.zip", "upload/etc"),
        (None, "proj.ZIP", "upload/proj"),
        (None, "..\\..\\evil/name.zip", "upload/name"),
        ("///", "ok.zip", "upload/ok"),
        (None, "...zip", "upload/upload-abcdefabcdef"),
        (None, None, "upload/upload-abcdefabcdef"),
        ("a" * 300, None, "upload/" + "a" * 100),
    ],
)
def test_upload_names_are_sanitised(
    repo_name: str | None, filename: str | None, expected: str
) -> None:
    assert upload_slug(repo_name, filename, "abcdef" * 11) == expected


def test_reupload_keeps_repo_id_and_changed_zip_is_a_new_snapshot(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    first_zip = make_zip({"a.py": "x = 1\n"})
    first = upload(client, first_zip, repo_name="demo").json()
    again = upload(client, first_zip, repo_name="demo").json()
    assert again["repo_id"] == first["repo_id"]
    assert (first["created"], again["created"]) == (True, False)

    changed_zip = make_zip({"a.py": "x = 2\n", "b.py": "y\n"})
    changed = upload(client, changed_zip, repo_name="demo").json()
    assert changed["created"] is True and changed["repo_id"] != first["repo_id"]
    assert paths(client, changed["repo_id"]) == ["a.py", "b.py"]
    assert paths(client, first["repo_id"]) == ["a.py"]  # earlier version untouched


def test_list_inspect_and_cascade_delete(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    repo_id = upload(client, make_zip({"a.py": "x = 1\n", "logo.png": "x"})).json()["repo_id"]
    assert [r["slug"] for r in client.get("/api/v1/repos").json()["items"]] == ["upload/demo"]
    detail = client.get(f"/api/v1/repos/{repo_id}/files").json()
    assert detail["skipped"] == [{"path": "logo.png", "reason": "binary_extension"}]
    assert client.delete(f"/api/v1/repos/{repo_id}").status_code == 200
    store = RepoStore(tmp_path / "repos.db")
    assert store.list_files(repo_id) == [] and store.list_skipped(repo_id) == []


# ------------------------------------------------------------------ auth and rate limiting


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_upload_requires_the_key_before_reading_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    parsed: list[bool] = []

    async def spy(_self: object) -> None:
        parsed.append(True)

    monkeypatch.setattr("starlette.formparsers.MultiPartParser.parse", spy)
    client = make_client(tmp_path, INGEST_API_KEY=KEY, APP_ENV="production")
    assert upload(client, make_zip({"a.py": "x\n"}), headers=headers).status_code == 401
    assert parsed == []


def test_upload_with_key_succeeds(tmp_path: Path) -> None:
    client = make_client(tmp_path, INGEST_API_KEY=KEY)
    resp = upload(client, make_zip({"a.py": "x\n"}), headers={"X-API-Key": KEY})
    assert resp.status_code == 200
    assert resp.headers["X-Content-Type-Options"] == "nosniff"


def test_upload_shares_the_ingest_rate_limit(tmp_path: Path) -> None:
    client = make_client(tmp_path, INGEST_RATE_LIMIT=2)
    data = make_zip({"a.py": "x\n"})
    assert [upload(client, data).status_code for _ in range(3)] == [200, 200, 429]
    github = client.post("/api/v1/repos/ingest", json={"repository": "acme/demo"})
    assert github.status_code == 429


# ------------------------------------------------------------------ security


def test_upload_larger_than_the_json_limit_is_accepted(tmp_path: Path) -> None:
    client = make_client(tmp_path, MAX_UPLOAD_BYTES=1024)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("a.py", "x = 1\n" * 2000)
    assert upload(client, buf.getvalue()).status_code == 200


def test_file_over_the_archive_cap_is_413(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small_limits(monkeypatch, max_zip_bytes=100)  # body still within the multipart allowance
    resp = upload(make_client(tmp_path), b"x" * 500)
    assert resp.status_code == 413 and resp.json()["error"]["code"] == "REPOSITORY_TOO_LARGE"


@pytest.mark.parametrize("chunked", [False, True])
def test_oversized_request_body_is_413_without_trusting_content_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunked: bool
) -> None:
    small_limits(monkeypatch, max_zip_bytes=1000)
    client = make_client(tmp_path)
    head = b'--B\r\nContent-Disposition: form-data; name="file"; filename="a.zip"\r\n\r\n'
    body = head + b"x" * 200_000 + b"\r\n--B--\r\n"

    def stream() -> Iterator[bytes]:
        yield from (body[i : i + 4096] for i in range(0, len(body), 4096))

    resp = client.post(
        URL,
        content=stream() if chunked else body,
        headers={"Content-Type": "multipart/form-data; boundary=B"},
    )
    assert resp.status_code == 413 and resp.json()["error"]["code"] == "REPOSITORY_TOO_LARGE"
    assert client.get("/api/v1/repos").json()["items"] == []


def test_decompression_bomb_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small_limits(monkeypatch, max_total_bytes=1024 * 1024)
    client = make_client(tmp_path)
    data = make_zip({f"f{i}.txt": b"\x00" * (1024 * 1024) for i in range(4)})
    assert len(data) < 10_000
    assert upload(client, data).status_code == 413
    assert client.get("/api/v1/repos").json()["items"] == []


def test_traversal_and_symlink_entries_are_skipped(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buf, "w") as zf:
        warnings.simplefilter("ignore")
        zf.writestr("proj/ok.py", "x = 1\n")
        zf.writestr("../escape.py", "bad\n")
        zf.writestr("proj/../../escape2.py", "bad\n")
        zf.writestr("/abs.py", "bad\n")
        link = zipfile.ZipInfo("proj/link")
        link.external_attr = 0o120777 << 16
        zf.writestr(link, "/etc/passwd")
    client = make_client(tmp_path)
    body = upload(client, buf.getvalue()).json()
    assert paths(client, body["repo_id"]) == ["ok.py"]
    assert body["skipped_by_reason"] == {"unsafe_path": 3, "symlink": 1}


@pytest.mark.parametrize("data", [b"", b"not a zip", make_zip({"a.py": "x\n"})[:30]])
def test_corrupt_upload_is_400(tmp_path: Path, data: bytes) -> None:
    resp = upload(make_client(tmp_path), data)
    assert resp.status_code == 400 and resp.json()["error"]["code"] == "INVALID_ARCHIVE"


@pytest.mark.parametrize(
    ("data", "limits"),
    [(b"not a zip", IngestLimits()), (b"x" * 500, IngestLimits(max_zip_bytes=100))],
)
def test_temp_file_is_closed_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: bytes, limits: IngestLimits
) -> None:
    created = []
    real = tempfile.SpooledTemporaryFile

    def tracking(*args, **kwargs):  # type: ignore[no-untyped-def]
        created.append(real(*args, **kwargs))
        return created[-1]

    store = RepoStore(tmp_path / "r.db")
    monkeypatch.setattr("app.ingest.service.tempfile.SpooledTemporaryFile", tracking)
    with pytest.raises(IngestError):
        ingest_upload(io.BytesIO(data), "a.zip", None, store, limits)
    assert len(created) == 1 and created[0].closed


def test_read_failure_is_an_infrastructure_error(tmp_path: Path) -> None:
    class Broken(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            raise OSError(5, "Input/output error")

    with pytest.raises(IngestError) as exc:
        ingest_upload(Broken(), "a.zip", None, RepoStore(tmp_path / "r.db"))
    assert exc.value.code == "INGEST_IO_ERROR" and exc.value.status_code == 500


def github_ingest(store: RepoStore, sha: str, limit: int) -> object:
    fetched = FetchedRepo(
        sha, RepoMetadata(full_name="Acme/Demo"), io.BytesIO(make_zip({"r/a.py": "x\n"}))
    )
    return ingest_repository(
        "acme/demo", None, store, fetch=lambda *_: fetched, max_snapshots=limit
    )


def test_quota_is_shared_with_github_snapshots(tmp_path: Path) -> None:
    github_ingest(RepoStore(tmp_path / "repos.db"), "1" * 40, 1)
    client = make_client(tmp_path, INGEST_MAX_SNAPSHOTS=1)
    resp = upload(client, make_zip({"a.py": "x\n"}))
    assert resp.status_code == 507 and resp.json()["error"]["code"] == "SNAPSHOT_QUOTA_EXCEEDED"


def test_concurrent_github_and_upload_ingests_cannot_exceed_quota(tmp_path: Path) -> None:
    store = RepoStore(tmp_path / "repos.db")
    limit, workers = 3, 10
    barrier = threading.Barrier(workers)
    results: list[object] = []

    def run(n: int) -> None:
        barrier.wait()
        try:
            if n % 2:
                results.append(github_ingest(store, f"{n:040x}", limit))
            else:
                data = io.BytesIO(make_zip({"a.py": f"x = {n}\n"}))
                results.append(
                    ingest_upload(data, f"{n}.zip", None, store, max_snapshots=limit)
                )
        except Exception as exc:  # noqa: BLE001 - inspected below
            results.append(exc)

    threads = [threading.Thread(target=run, args=(n,)) for n in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    errors = [r for r in results if isinstance(r, Exception)]
    assert all(getattr(e, "code", None) == "SNAPSHOT_QUOTA_EXCEEDED" for e in errors), errors
    assert len(results) - len(errors) == limit
    assert len(store.list_repos()) == limit
