"""Repository ingestion: take a pinned archive, filter files, persist the result.

Repository contents are treated purely as data: nothing is executed, imported or interpreted.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import stat
import struct
import tempfile
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable
from functools import partial
from typing import BinaryIO, NamedTuple

from app.ingest.errors import IngestError, storage_failure
from app.ingest.filters import (
    IngestLimits,
    common_top_folder,
    count_lines,
    decode_text,
    detect_language,
    normalize_archive_path,
    skip_reason_for_path,
)
from app.ingest.github_source import fetch_repository, parse_repository
from app.ingest.schemas import IngestSummary
from app.ingest.service_types import FetchedRepo, IngestedFile, RepoMetadata, SkippedFile
from app.ingest.spool import (
    CHUNK_BYTES,
    SPOOL_MEMORY_BYTES,
    declared_entry_count,
    spool_chunks,
)
from app.ingest.store import RepoStore

logger = logging.getLogger(__name__)

Fetcher = Callable[[str, str | None, str | None, IngestLimits], FetchedRepo]

# Errors that mean the archive *bytes* are bad (corrupt, truncated, encrypted, unsupported).
# For one entry this becomes a per-file ``read_error`` skip; while opening the archive it
# becomes INVALID_ARCHIVE. OSError is deliberately NOT here: a disk or read failure is an
# infrastructure problem, never a reason to quietly drop a file (see ``storage_failure``).
_MALFORMED_ERRORS = (
    zipfile.BadZipFile,
    zlib.error,
    EOFError,
    RuntimeError,  # encrypted entries
    NotImplementedError,  # unsupported zip feature version
    OverflowError,
    struct.error,
    UnicodeDecodeError,  # corrupt UTF-8 file names in the central directory
)

# GitHub zipballs use these two methods only. Anything else (bzip2/lzma/...) is skipped
# up front, which also keeps unusual decoders (whose failures surface as OSError) out.
_SUPPORTED_COMPRESSION = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)

# Largest possible end-of-central-directory region (22-byte record + 64 KiB comment).
_TAIL_PROBE_BYTES = 65_557


def _too_many_entries(limits: IngestLimits) -> IngestError:
    return IngestError(
        f"Repository has more than {limits.max_entries} entries.",
        code="REPOSITORY_TOO_LARGE",
        status_code=413,
    )


class ExtractionResult(NamedTuple):
    files: list[IngestedFile]
    skipped: list[SkippedFile]
    duplicate_entries: int  # extra archive entries sharing an already-seen path (ignored)


def extract_files(
    archive_source: bytes | BinaryIO, limits: IngestLimits, detect_root: bool = False
) -> ExtractionResult:
    """Read a repository zip and apply all filters. Nothing is extracted to disk.

    By default every entry's first folder is dropped (GitHub zipball layout). With
    ``detect_root`` (uploads) it is dropped only if one folder wraps the whole archive.

    A single unreadable entry is recorded as skipped (``read_error``) rather than aborting
    the whole ingest. When two entries share a path, the first is kept and the rest counted.
    """
    stream = io.BytesIO(archive_source) if isinstance(archive_source, bytes) else archive_source
    # zipfile reports *any* OSError while locating the end-of-central-directory record as
    # "not a zip file", which would disguise a failing disk as bad input. Probe the stream
    # ourselves first so a real I/O failure is raised as one.
    try:
        archive_size = stream.seek(0, io.SEEK_END)
        stream.seek(max(0, archive_size - _TAIL_PROBE_BYTES))
        stream.read()
        declared = declared_entry_count(stream)
        stream.seek(0)
    except OSError as exc:
        logger.error("Storage failure reading archive: %s", exc.__class__.__name__)
        raise storage_failure() from exc
    # Refused before ZipFile builds an object for every central directory entry.
    if declared is not None and declared > limits.max_entries:
        raise _too_many_entries(limits)
    try:
        archive = zipfile.ZipFile(stream)
    except _MALFORMED_ERRORS as exc:
        raise IngestError(
            "Downloaded archive is not a valid zip file.", code="INVALID_ARCHIVE", status_code=502
        ) from exc
    except OSError as exc:
        logger.error("Storage failure opening archive: %s", exc.__class__.__name__)
        raise storage_failure() from exc

    with archive:
        entries = [i for i in archive.infolist() if not i.is_dir()]
        if len(entries) > limits.max_entries:
            raise _too_many_entries(limits)
        if sum(i.file_size for i in entries) > limits.max_total_bytes:
            raise IngestError(
                f"Repository exceeds the {limits.max_total_bytes} byte uncompressed limit.",
                code="REPOSITORY_TOO_LARGE",
                status_code=413,
            )

        files: list[IngestedFile] = []
        skipped: list[SkippedFile] = []
        seen: set[str] = set()
        duplicates = 0
        wrapper = common_top_folder([i.filename for i in entries]) if detect_root else None
        for info in sorted(entries, key=lambda i: i.filename):
            strip_top = not detect_root or (
                wrapper is not None and info.filename.startswith(f"{wrapper}/")
            )
            path = normalize_archive_path(info.filename, strip_top)
            record_path = path if path is not None else info.filename
            if record_path in seen:
                duplicates += 1
                continue
            seen.add(record_path)
            if path is None:
                skipped.append(SkippedFile(info.filename, "unsafe_path"))
                continue
            if stat.S_ISLNK(info.external_attr >> 16):
                skipped.append(SkippedFile(path, "symlink"))
                continue
            reason = skip_reason_for_path(path)
            if reason:
                skipped.append(SkippedFile(path, reason))
                continue
            if len(files) >= limits.max_files:
                skipped.append(SkippedFile(path, "file_limit_reached"))
                continue
            if info.file_size > limits.max_file_bytes:
                skipped.append(SkippedFile(path, "too_large"))
                continue

            if info.compress_type not in _SUPPORTED_COMPRESSION:
                skipped.append(SkippedFile(path, "unsupported_compression"))
                continue
            if not 0 <= info.header_offset < archive_size:
                # Corrupt central directory (zipfile would raise a bare ValueError on seek).
                skipped.append(SkippedFile(path, "read_error"))
                continue

            try:
                with archive.open(info) as handle:
                    data = handle.read(limits.max_file_bytes + 1)  # bounded even if header lies
            except _MALFORMED_ERRORS as exc:
                logger.warning("Could not read archive entry (%s)", exc.__class__.__name__)
                skipped.append(SkippedFile(path, "read_error"))
                continue
            except OSError as exc:
                logger.error("Storage failure reading archive: %s", exc.__class__.__name__)
                raise storage_failure() from exc
            text, reason = decode_text(data, limits)
            if text is None:
                skipped.append(SkippedFile(path, reason or "unreadable"))
                continue
            files.append(
                IngestedFile(
                    path=path,
                    language=detect_language(path),
                    size_bytes=len(data),
                    line_count=count_lines(text),
                    sha256=hashlib.sha256(data).hexdigest(),
                    content=text,
                )
            )
    return ExtractionResult(files, skipped, duplicates)


def ingest_repository(
    repository: str,
    ref: str | None,
    store: RepoStore,
    token: str | None = None,
    limits: IngestLimits | None = None,
    fetch: Fetcher | None = None,
    max_snapshots: int | None = None,
    public_only: bool = False,
) -> IngestSummary:
    """Validate the URL, fetch metadata and snapshot, filter files, and store the result.

    Safe to call repeatedly or concurrently: the same repository at the same commit is
    refreshed in place. ``max_snapshots`` caps how many snapshots the store may hold.
    ``public_only`` refuses private GitHub repositories before anything is downloaded.
    """
    cfg = limits or IngestLimits()
    slug = parse_repository(repository)
    fetcher = fetch or (
        partial(fetch_repository, public_only=True) if public_only else fetch_repository
    )
    fetched = fetcher(slug, ref, token, cfg)
    try:
        files, skipped, duplicates = extract_files(fetched.archive, cfg)
    finally:
        fetched.archive.close()

    # Identity comes from GitHub's canonical name, so 'Acme/Demo' and 'acme/demo' collapse.
    canonical = parse_repository(fetched.metadata.full_name)
    return _store_snapshot(
        store, canonical, fetched.metadata, fetched.commit_sha, ref,
        ExtractionResult(files, skipped, duplicates), max_snapshots,
    )


def _safe_name(value: str) -> str:
    """Reduce untrusted text to [A-Za-z0-9._-], without leading or trailing dots or dashes."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-")[:100].rstrip(".-")


def upload_slug(repo_name: str | None, filename: str | None, digest: str) -> str:
    """'upload/<name>' from the form field, else the filename, else the content hash."""
    base = re.split(r"[/\\]", filename or "")[-1]
    if base.lower().endswith(".zip"):
        base = base[:-4]
    name = _safe_name(repo_name or "") or _safe_name(base) or f"upload-{digest[:12]}"
    return f"upload/{name}"


def ingest_upload(
    source: BinaryIO,
    filename: str | None,
    repo_name: str | None,
    store: RepoStore,
    limits: IngestLimits | None = None,
    max_snapshots: int | None = None,
) -> IngestSummary:
    """Ingest a user-supplied zip. Its SHA-256 plays the role of the commit identifier."""
    cfg = limits or IngestLimits()
    digest = hashlib.sha256()
    archive = tempfile.SpooledTemporaryFile(max_size=SPOOL_MEMORY_BYTES)  # noqa: SIM115
    try:
        try:
            chunks = iter(partial(source.read, CHUNK_BYTES), b"")
            spool_chunks(chunks, archive, cfg.max_zip_bytes, on_chunk=digest.update)
            archive.seek(0)
        except OSError as exc:
            logger.error("Storage failure while spooling upload: %s", exc.__class__.__name__)
            raise storage_failure() from exc
        try:
            extracted = extract_files(archive, cfg, detect_root=True)
        except IngestError as exc:
            if exc.code != "INVALID_ARCHIVE":
                raise
            raise IngestError(
                "Uploaded file is not a valid zip archive.",
                code="INVALID_ARCHIVE",
                status_code=400,
            ) from exc
    finally:
        archive.close()

    sha = digest.hexdigest()
    slug = upload_slug(repo_name, filename, sha)
    return _store_snapshot(
        store, slug, RepoMetadata(full_name=slug), sha, None, extracted, max_snapshots
    )


def _store_snapshot(
    store: RepoStore,
    repository: str,
    meta: RepoMetadata,
    commit_sha: str,
    ref: str | None,
    extracted: ExtractionResult,
    max_snapshots: int | None,
) -> IngestSummary:
    """Persist one snapshot (quota enforced atomically by the store) and describe it."""
    files, skipped, duplicates = extracted
    repo_id, created = store.save_snapshot(
        meta, commit_sha, ref, files, skipped, max_snapshots=max_snapshots
    )
    reasons = Counter(s.reason for s in skipped)
    warnings: list[str] = []
    if reasons.get("read_error"):
        warnings.append(f"{reasons['read_error']} file(s) could not be read from the archive.")
    if reasons.get("file_limit_reached"):
        warnings.append(
            f"File limit reached; {reasons['file_limit_reached']} file(s) were not ingested."
        )
    if duplicates:
        warnings.append(
            f"{duplicates} duplicate archive entr{'y' if duplicates == 1 else 'ies'} ignored; "
            "the first occurrence of each path was kept."
        )
    return IngestSummary(
        repo_id=repo_id,
        repository=repository,
        github_repo_id=meta.github_id,
        commit_sha=commit_sha,
        ref=ref,
        created=created,
        default_branch=meta.default_branch,
        description=meta.description,
        html_url=meta.html_url,
        primary_language=meta.primary_language,
        is_private=meta.is_private,
        is_fork=meta.is_fork,
        is_archived=meta.is_archived,
        file_count=len(files),
        skipped_count=len(skipped),
        total_bytes=sum(f.size_bytes for f in files),
        languages=dict(Counter(f.language or "other" for f in files)),
        skipped_by_reason=dict(reasons),
        warnings=warnings,
    )
