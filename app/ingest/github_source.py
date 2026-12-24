"""Fetch public GitHub repository metadata and a commit-pinned snapshot (zip).

Only GitHub's REST API is used. Nothing from the repository is executed or interpreted.
The token, when configured, is sent only to api.github.com and is never logged or returned.
"""

from __future__ import annotations

import logging
import re
import tempfile
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

from app.github.client import GitHubClient
from app.ingest.errors import IngestError, storage_failure
from app.ingest.filters import IngestLimits
from app.ingest.service_types import FetchedRepo, RepoMetadata
from app.ingest.spool import SPOOL_MEMORY_BYTES, archive_too_large, spool_chunks

logger = logging.getLogger(__name__)

API_BASE = "https://api.github.com"
SLUG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}$")
REF_RE = re.compile(r"^[A-Za-z0-9._/\-]{1,200}$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
MAX_DESCRIPTION_CHARS = 500


def parse_repository(value: str) -> str:
    """Return a safe 'owner/repo' slug or raise IngestError (blocks SSRF and path tricks)."""
    try:
        slug = GitHubClient().validate_repository_url(value)
    except ValueError as exc:
        raise IngestError(str(exc), code="INVALID_REPOSITORY", status_code=400) from exc
    if slug.lower().endswith(".git"):
        slug = slug[:-4]
    owner, _, name = slug.partition("/")
    if not SLUG_RE.match(slug) or name in (".", ".."):
        raise IngestError(
            f"'{slug}' is not a valid GitHub owner/repo name.",
            code="INVALID_REPOSITORY",
            status_code=400,
        )
    return f"{owner}/{name}"


def validate_ref(ref: str | None) -> str:
    """Validate a branch, tag or SHA; default to HEAD (the default branch)."""
    if not ref or not ref.strip():
        return "HEAD"
    ref = ref.strip()
    if not REF_RE.match(ref) or ".." in ref or ref.startswith("/") or ref.endswith("/"):
        raise IngestError("Invalid git ref.", code="INVALID_REF", status_code=400)
    return ref


def _headers(token: str | None, accept: str) -> dict[str, str]:
    headers = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _rate_limit_details(resp: httpx.Response) -> dict[str, object]:
    details: dict[str, object] = {}
    reset = resp.headers.get("x-ratelimit-reset")
    if reset and reset.isdigit():
        details["reset_at"] = datetime.fromtimestamp(int(reset), tz=timezone.utc).isoformat()
    remaining = resp.headers.get("x-ratelimit-remaining")
    if remaining is not None:
        details["remaining"] = remaining
    retry_after = resp.headers.get("retry-after")
    if retry_after and retry_after.isdigit():
        details["retry_after_seconds"] = int(retry_after)
    return details


def _raise_for_status(resp: httpx.Response, slug: str, ref: str | None = None) -> None:
    """Translate GitHub HTTP errors into specific, user-actionable IngestErrors."""
    code = resp.status_code
    if code == 200:
        return
    if code == 401:
        raise IngestError(
            "GitHub rejected the configured GITHUB_TOKEN.",
            code="GITHUB_AUTH_FAILED",
            status_code=502,
        )
    # Primary limit (remaining == 0), secondary/abuse limit (Retry-After), or explicit 429.
    if (
        code == 429
        or (code == 403 and resp.headers.get("x-ratelimit-remaining") == "0")
        or (code == 403 and "retry-after" in resp.headers)
    ):
        raise IngestError(
            "GitHub API rate limit reached. Set GITHUB_TOKEN for a higher limit or retry later.",
            code="GITHUB_RATE_LIMITED",
            status_code=429,
            details=_rate_limit_details(resp),
        )
    if code == 403:
        raise IngestError(
            f"Access to {slug} was denied by GitHub.",
            code="REPOSITORY_ACCESS_DENIED",
            status_code=403,
        )
    if code == 404:
        raise IngestError(
            f"Repository not found, or it is private and not visible to this token: {slug}.",
            code="REPOSITORY_NOT_FOUND",
            status_code=404,
        )
    if code == 409:
        raise IngestError(
            f"Repository {slug} is empty.", code="REPOSITORY_EMPTY", status_code=422
        )
    if code == 422:
        raise IngestError(
            f"Ref '{ref or 'HEAD'}' does not exist in {slug}.",
            code="REF_NOT_FOUND",
            status_code=404,
        )
    raise IngestError(
        f"GitHub returned HTTP {code}.", code="GITHUB_ERROR", status_code=502
    )


def _parse_metadata(payload: object, requested_slug: str) -> RepoMetadata:
    if not isinstance(payload, dict):
        raise IngestError(
            "GitHub returned an unexpected metadata response.",
            code="GITHUB_ERROR",
            status_code=502,
        )
    full_name = str(payload.get("full_name") or requested_slug)
    if not SLUG_RE.match(full_name):
        raise IngestError(
            "GitHub returned an unexpected repository name.",
            code="GITHUB_ERROR",
            status_code=502,
        )
    description = payload.get("description")
    raw_id = payload.get("id")
    raw_size = payload.get("size")
    return RepoMetadata(
        full_name=full_name,
        github_id=raw_id if isinstance(raw_id, int) else None,
        default_branch=str(payload["default_branch"]) if payload.get("default_branch") else None,
        description=str(description)[:MAX_DESCRIPTION_CHARS] if description else None,
        html_url=str(payload["html_url"]) if payload.get("html_url") else None,
        primary_language=str(payload["language"]) if payload.get("language") else None,
        size_kb=raw_size if isinstance(raw_size, int) else None,
        is_private=bool(payload.get("private", False)),
        is_fork=bool(payload.get("fork", False)),
        is_archived=bool(payload.get("archived", False)),
    )


def fetch_repository(
    slug: str,
    ref: str | None,
    token: str | None,
    limits: IngestLimits,
    client: httpx.Client | None = None,
    public_only: bool = False,
) -> FetchedRepo:
    """Fetch metadata, resolve ``ref`` to a commit SHA, and stream that snapshot's zip.

    The returned archive is a spooled temp file the caller must close. ``public_only`` refuses
    a repository right after the metadata request unless GitHub says that it is not private.
    """
    safe_ref = validate_ref(ref)
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    archive = tempfile.SpooledTemporaryFile(max_size=SPOOL_MEMORY_BYTES)  # noqa: SIM115
    try:
        meta_resp = http.get(
            f"{API_BASE}/repos/{slug}",
            headers=_headers(token, "application/vnd.github+json"),
        )
        _raise_for_status(meta_resp, slug)
        payload = meta_resp.json()
        metadata = _parse_metadata(payload, slug)
        # Read from the payload, not metadata.is_private, which is False when the field is absent.
        if public_only and payload.get("private") is not False:
            raise IngestError(
                "Private repositories cannot be ingested in public demo mode.",
                code="PRIVATE_REPOSITORY",
                status_code=403,
            )

        sha_resp = http.get(
            f"{API_BASE}/repos/{slug}/commits/{quote(safe_ref, safe='/')}",
            headers=_headers(token, "application/vnd.github.sha"),
        )
        _raise_for_status(sha_resp, slug, safe_ref)
        commit_sha = sha_resp.text.strip()
        if not SHA_RE.match(commit_sha):
            raise IngestError(
                "GitHub returned an unexpected commit identifier.",
                code="GITHUB_ERROR",
                status_code=502,
            )

        with http.stream(
            "GET",
            f"{API_BASE}/repos/{slug}/zipball/{commit_sha}",
            headers=_headers(token, "application/vnd.github+json"),
        ) as resp:
            _raise_for_status(resp, slug)
            declared = resp.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > limits.max_zip_bytes:
                raise archive_too_large(limits.max_zip_bytes)
            spool_chunks(resp.iter_bytes(), archive, limits.max_zip_bytes)
        archive.seek(0)
        return FetchedRepo(commit_sha=commit_sha, metadata=metadata, archive=archive)
    except httpx.TimeoutException as exc:
        archive.close()
        raise IngestError(
            "Timed out while contacting GitHub.", code="GITHUB_TIMEOUT", status_code=504
        ) from exc
    except httpx.HTTPError as exc:
        archive.close()
        logger.warning("GitHub request failed: %s", exc.__class__.__name__)
        raise IngestError(
            "Could not reach GitHub.", code="GITHUB_UNREACHABLE", status_code=502
        ) from exc
    except ValueError as exc:  # malformed JSON from the metadata call
        archive.close()
        raise IngestError(
            "GitHub returned an unreadable response.", code="GITHUB_ERROR", status_code=502
        ) from exc
    except OSError as exc:  # e.g. disk full while spooling the download
        archive.close()
        logger.error("Storage failure while spooling archive: %s", exc.__class__.__name__)
        raise storage_failure() from exc
    except BaseException:
        archive.close()
        raise
    finally:
        if owns_client:
            http.close()
