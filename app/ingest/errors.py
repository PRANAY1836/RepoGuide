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
