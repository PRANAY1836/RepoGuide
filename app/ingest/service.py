"""Repository ingestion: download a pinned snapshot, filter files, persist the result.

Repository contents are treated purely as data: nothing is executed, imported or interpreted.
"""

from __future__ import annotations

import hashlib
import io
import logging
import stat
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable
from typing import BinaryIO

from app.ingest.errors import IngestError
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

# Errors that can occur while reading a single (possibly corrupt or encrypted) zip entry.
_ENTRY_READ_ERRORS = (
    zipfile.BadZipFile,
    zlib.error,
    EOFError,
    RuntimeError,  # encrypted entries
    NotImplementedError,  # unsupported compression method
)


def extract_files(
    archive_source: bytes | BinaryIO, limits: IngestLimits
) -> tuple[list[IngestedFile], list[SkippedFile]]:
    """Read a GitHub zipball and apply all filters. Nothing is written to disk.

    A single unreadable entry is recorded as skipped (``read_error``) rather than aborting
    the whole ingest.
    """
    stream = io.BytesIO(archive_source) if isinstance(archive_source, bytes) else archive_source
    try:
        archive = zipfile.ZipFile(stream)
    except zipfile.BadZipFile as exc:
        raise IngestError(
            "Downloaded archive is not a valid zip file.", code="INVALID_ARCHIVE", status_code=502
        ) from exc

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
        for info in sorted(entries, key=lambda i: i.filename):
            path = normalize_archive_path(info.filename)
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

            try:
                with archive.open(info) as handle:
                    data = handle.read(limits.max_file_bytes + 1)  # bounded even if header lies
            except _ENTRY_READ_ERRORS as exc:
                logger.warning("Could not read archive entry (%s)", exc.__class__.__name__)
                skipped.append(SkippedFile(path, "read_error"))
                continue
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
    return files, skipped


def ingest_repository(
    repository: str,
    ref: str | None,
    store: RepoStore,
    token: str | None = None,
    limits: IngestLimits | None = None,
    fetch: Fetcher | None = None,
) -> IngestSummary:
    """Validate the URL, fetch metadata and snapshot, filter files, and store the result.

    Safe to call repeatedly: the same repository at the same commit is refreshed in place.
    """
    cfg = limits or IngestLimits()
    slug = parse_repository(repository)
    fetcher = fetch or (lambda s, r, t, lim: fetch_repository(s, r, t, lim))
    fetched = fetcher(slug, ref, token, cfg)
    try:
        files, skipped = extract_files(fetched.archive, cfg)
    finally:
        fetched.archive.close()

    # Identity comes from GitHub's canonical name, so 'Acme/Demo' and 'acme/demo' collapse.
    canonical = parse_repository(fetched.metadata.full_name)
    repo_id, created = store.save_snapshot(
        fetched.metadata, fetched.commit_sha, ref, files, skipped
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
