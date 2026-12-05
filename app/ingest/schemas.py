"""API request and response models for repository ingestion."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    repository: str = Field(
        ..., min_length=3, max_length=300, description="'owner/repo' or a github.com URL."
    )
    ref: str | None = Field(
        default=None, max_length=200, description="Branch, tag or commit SHA. Defaults to HEAD."
    )


class IngestSummary(BaseModel):
    repo_id: int
    repository: str = Field(
        description="Canonical 'Owner/Repo' from GitHub, or 'upload/<name>' for a zip upload."
    )
    github_repo_id: int | None = None
    commit_sha: str = Field(description="Git commit SHA, or the zip's SHA-256 for an upload.")
    ref: str | None = None
    created: bool = Field(description="False when an existing snapshot was refreshed.")
    default_branch: str | None = None
    description: str | None = None
    html_url: str | None = None
    primary_language: str | None = None
    is_private: bool = False
    is_fork: bool = False
    is_archived: bool = False
    file_count: int
    skipped_count: int
    total_bytes: int
    languages: dict[str, int] = Field(default_factory=dict)
    skipped_by_reason: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(
        default_factory=list, description="Partial-failure notes; empty means a clean ingest."
    )
