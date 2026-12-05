"""Ingestion-specific API errors."""

from __future__ import annotations

from app.errors import BuildSleuthError


class IngestError(BuildSleuthError):
    """Raised when a repository cannot be fetched, validated or unpacked."""

    def __init__(
        self,
        message: str,
        code: str = "INGEST_ERROR",
        status_code: int = 400,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)


def storage_failure() -> IngestError:
    """A genuine local I/O failure (disk full, read error). Never treated as bad input."""
    return IngestError(
        "A storage error occurred while processing the repository archive.",
        code="INGEST_IO_ERROR",
        status_code=500,
    )
