"""Bounded copying of an incoming archive into a temp file, shared by every ingest source."""

from __future__ import annotations

import io
import struct
from collections.abc import Callable, Iterable
from typing import BinaryIO

from app.ingest.errors import IngestError

SPOOL_MEMORY_BYTES = 8 * 1024 * 1024  # larger archives spill to a temp file on disk
CHUNK_BYTES = 64 * 1024

# End-of-central-directory (EOCD) structures, as laid out in the ZIP specification.
_EOCD = struct.Struct("<4s4H2LH")
_ZIP64_LOCATOR = struct.Struct("<4sLQL")
_ZIP64_EOCD = struct.Struct("<4sQ2H2L4Q")
_CENTRAL_ENTRY_MIN_BYTES = 46
_EOCD_TAIL_BYTES = _ZIP64_EOCD.size + _ZIP64_LOCATOR.size + _EOCD.size + 0xFFFF


def declared_entry_count(stream: BinaryIO) -> int | None:
    """The entry count in the archive's EOCD record, read from a bounded tail only.

    Returns None when the records are missing, inconsistent or ambiguous, so the caller
    leaves the verdict to ``zipfile``. The count covers directory entries too. It is what
    the archive *declares*: ``zipfile`` ignores it, so an understated count is not caught
    here.
    """
    size = stream.seek(0, io.SEEK_END)
    stream.seek(max(0, size - _EOCD_TAIL_BYTES))
    tail = stream.read(_EOCD_TAIL_BYTES)
    # The same record zipfile picks: a comment-less one at the very end, else the last one.
    at = len(tail) - _EOCD.size
    if at < 0 or not (tail[at:].startswith(b"PK\x05\x06") and tail.endswith(b"\0\0")):
        at = tail.rfind(b"PK\x05\x06")
    if at < 0 or len(tail) - at < _EOCD.size:
        return None
    _, disk, cd_disk, on_disk, total, cd_size, _, comment = _EOCD.unpack_from(tail, at)
    if comment > len(tail) - at - _EOCD.size:
        return None
    locator = at - _ZIP64_LOCATOR.size
    if total == 0xFFFF and locator >= 0 and tail.startswith(b"PK\x06\x07", locator):
        record = locator - _ZIP64_EOCD.size
        if record < 0 or not tail.startswith(b"PK\x06\x06", record):
            return None
        fields = _ZIP64_EOCD.unpack_from(tail, record)
        disk, cd_disk, on_disk, total, cd_size = fields[4:9]
    if disk or cd_disk or on_disk != total:
        return None
    # A directory too small to hold that many entries means the count cannot be trusted.
    if total * _CENTRAL_ENTRY_MIN_BYTES > cd_size or cd_size > size:
        return None
    return total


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
