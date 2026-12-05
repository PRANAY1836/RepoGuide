"""Bounded copying of an incoming archive into a temp file, shared by every ingest source."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import BinaryIO

from app.ingest.errors import IngestError

SPOOL_MEMORY_BYTES = 8 * 1024 * 1024  # larger archives spill to a temp file on disk
CHUNK_BYTES = 64 * 1024


def archive_too_large(max_bytes: int) -> IngestError:
    return IngestError(
        f"Repository archive exceeds the {max_bytes} byte limit.",
        code="REPOSITORY_TOO_LARGE",
        status_code=413,
    )


def spool_chunks(
    chunks: Iterable[bytes],
    archive: BinaryIO,
    max_bytes: int,
    on_chunk: Callable[[bytes], object] | None = None,
) -> int:
    """Copy ``chunks`` into ``archive``, counting real bytes (declared sizes are ignored)."""
    written = 0
    for chunk in chunks:
        written += len(chunk)
        if written > max_bytes:
            raise archive_too_large(max_bytes)
        if on_chunk:
            on_chunk(chunk)
        archive.write(chunk)
    return written
