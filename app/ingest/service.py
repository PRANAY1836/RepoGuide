"""Repository ingestion: download a pinned snapshot, filter files, persist the result.

Repository contents are treated purely as data: nothing is executed, imported or interpreted.
"""

from __future__ import annotations

import hashlib
import io
import logging
import stat
import struct
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable
from typing import BinaryIO, NamedTuple

from app.ingest.errors import IngestError, storage_failure
from app.ingest.filters import (
    IngestLimits,
    count_lines,
    decode_text,
    detect_language,
    normalize_archive_path,
    skip_reason_for_path,
)
from app.ingest.github_source import fetch_repository, parse_repository
from app.ingest.schemas import IngestSummary
from app.ingest.service_types import FetchedRepo, IngestedFile, SkippedFile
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


class ExtractionResult(NamedTuple):
    files: list[IngestedFile]
    skipped: list[SkippedFile]
    duplicate_entries: int  # extra archive entries sharing an already-seen path (ignored)


def extract_files(archive_source: bytes | BinaryIO, limits: IngestLimits) -> ExtractionResult:
    """Read a GitHub zipball and apply all filters. Nothing is written to disk.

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
        stream.seek(0)
    except OSError as exc:
        logger.error("Storage failure reading archive: %s", exc.__class__.__name__)
        raise storage_failure() from exc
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
            raise IngestError(
                f"Repository has more than {limits.max_entries} entries.",
                code="REPOSITORY_TOO_LARGE",
                status_code=413,
            )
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
        for info in sorted(entries, key=lambda i: i.filename):
            path = normalize_archive_path(info.filename)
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
) -> IngestSummary:
    """Validate the URL, fetch metadata and snapshot, filter files, and store the result.

    Safe to call repeatedly or concurrently: the same repository at the same commit is
    refreshed in place. ``max_snapshots`` caps how many snapshots the store may hold.
    """
    cfg = limits or IngestLimits()
    slug = parse_repository(repository)
    fetcher = fetch or (lambda s, r, t, lim: fetch_repository(s, r, t, lim))
    fetched = fetcher(slug, ref, token, cfg)
    try:
        files, skipped, duplicates = extract_files(fetched.archive, cfg)
    finally:
        fetched.archive.close()

    # Identity comes from GitHub's canonical name, so 'Acme/Demo' and 'acme/demo' collapse.
    canonical = parse_repository(fetched.metadata.full_name)
    repo_id, created = store.save_snapshot(
        fetched.metadata, fetched.commit_sha, ref, files, skipped, max_snapshots=max_snapshots
    )
    meta = fetched.metadata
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
        repository=canonical,
        github_repo_id=meta.github_id,
        commit_sha=fetched.commit_sha,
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
