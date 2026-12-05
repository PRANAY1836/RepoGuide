"""The EOCD entry-count check runs before ``zipfile`` and never rejects a sound archive."""

from __future__ import annotations

import io
import struct
import zipfile

import pytest

from app.ingest.errors import IngestError
from app.ingest.filters import IngestLimits
from app.ingest.service import extract_files
from app.ingest.spool import declared_entry_count


def make_zip(entries: int, comment: bytes = b"") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for number in range(entries):
            archive.writestr(f"r/f{number}.py", "x = 1\n")
        archive.comment = comment
    return buffer.getvalue()


def as_zip64(data: bytes) -> bytes:
    """Rewrite a plain archive so its counts live in ZIP64 records."""
    at = data.rfind(b"PK\x05\x06")
    _, _, _, _, total, size, offset, _ = struct.unpack_from("<4s4H2LH", data, at)
    record = struct.pack(
        "<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, total, total, size, offset
    )
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 0, at, 1)
    end = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, size, offset, 0)
    return data[:at] + record + locator + end


def forbid_zipfile(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("ZipFile was invoked")

    monkeypatch.setattr(zipfile, "ZipFile", fail)


@pytest.mark.parametrize(
    "data",
    [make_zip(3), make_zip(3, b"note"), make_zip(3, b"c" * 65535), as_zip64(make_zip(3))],
    ids=["plain", "comment", "longest-comment", "zip64"],
)
def test_over_limit_is_rejected_before_zipfile(
    data: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbid_zipfile(monkeypatch)
    with pytest.raises(IngestError) as caught:
        extract_files(data, IngestLimits(max_entries=2))
    assert (caught.value.status_code, caught.value.code) == (413, "REPOSITORY_TOO_LARGE")
    assert caught.value.message == "Repository has more than 2 entries."


@pytest.mark.parametrize(
    "data",
    [make_zip(3), make_zip(3, b"note"), as_zip64(make_zip(3))],
    ids=["plain", "comment", "zip64"],
)
def test_archive_at_the_limit_is_accepted(data: bytes) -> None:
    assert len(extract_files(data, IngestLimits(max_entries=3)).files) == 3


def test_real_zip64_count_above_65535_is_read() -> None:
    assert declared_entry_count(io.BytesIO(make_zip(65_536))) == 65_536


def patched(offset: int, value: int) -> bytes:
    data = bytearray(make_zip(3))
    struct.pack_into("<H", data, data.rfind(b"PK\x05\x06") + offset, value)
    return bytes(data)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not a zip",
        b"PK\x05\x06",
        patched(10, 60_000),  # total disagrees with the per-disk count
        patched(4, 1),  # claims to be a multi-disk archive
        patched(20, 500),  # comment longer than the file
    ],
)
def test_ambiguous_records_are_left_to_zipfile(data: bytes) -> None:
    assert declared_entry_count(io.BytesIO(data)) is None


def test_count_too_large_for_its_directory_is_not_trusted() -> None:
    data = bytearray(make_zip(3))
    struct.pack_into("<2H", data, data.rfind(b"PK\x05\x06") + 8, 60_000, 60_000)
    assert declared_entry_count(io.BytesIO(bytes(data))) is None
