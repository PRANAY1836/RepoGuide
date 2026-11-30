"""Plain data types shared by the ingestion service, GitHub source and store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO


@dataclass(frozen=True)
class RepoMetadata:
    """Repository facts reported by GitHub. All text is untrusted data, never instructions."""

    full_name: str  # canonical 'Owner/Repo' casing as GitHub reports it
    github_id: int | None = None
    default_branch: str | None = None
    description: str | None = None
    html_url: str | None = None
    primary_language: str | None = None
    size_kb: int | None = None
    is_private: bool = False
    is_fork: bool = False
    is_archived: bool = False


@dataclass
class FetchedRepo:
    """Result of a download: pinned commit, metadata, and a seekable zip stream.

    The archive is a spooled temp file (RAM up to a small threshold, then disk), so a large
    repository is never held fully in memory. The caller must close it.
    """

    commit_sha: str
    metadata: RepoMetadata
    archive: BinaryIO


@dataclass(frozen=True)
class IngestedFile:
    path: str
    language: str | None
    size_bytes: int
    line_count: int
    sha256: str
    content: str


@dataclass(frozen=True)
class SkippedFile:
    path: str
    reason: str
