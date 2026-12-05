"""HTTP client the RepoGuide UI uses to talk to the FastAPI backend.

The UI never opens the databases itself, so authentication and rate limits always apply.
The API key travels only in the ``X-API-Key`` header and is scrubbed from every error.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import httpx

API_KEY_HEADER = "X-API-Key"  # must match require_repo_access in app/main.py
DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# Ingest, index, ask and learn can legitimately take minutes.
_TIMEOUT = httpx.Timeout(300.0, connect=5.0)
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_MAX_HISTORY_TURNS = 10
_MAX_TURN_CHARS = 8000


def locked_api_url(environ: Mapping[str, str]) -> str | None:
    """The only backend URL the UI may use when locked, or None when users may edit it.

    A hosted UI sends requests from the server, so a free-form URL would let any visitor
    aim them at internal addresses.
    """
    locked = (
        environ.get("APP_ENV", "").strip().lower() == "production"
        or environ.get("REPOGUIDE_LOCK_API_URL", "").strip().lower() == "true"
    )
    if not locked:
        return None
    return environ.get("REPOGUIDE_API_URL", "").strip() or DEFAULT_BASE_URL


class RepoGuideClientError(Exception):
    """A failed call. ``status_code`` is 0 when no HTTP response was received."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(f"{code} ({status_code}): {message}")
        self.status_code = status_code
        self.code = code
        self.message = message


class RepoGuideClient:
    """Thin wrapper over the REST API. Pass ``transport`` or ``client`` to run offline."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self._api_key = (api_key or "").strip()
        self._transport = transport
        self._client = client  # owned by the caller; its own base URL is used

    def __repr__(self) -> str:
        return f"RepoGuideClient(base_url={self.base_url!r})"

    # ------------------------------------------------------------------ endpoints

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=httpx.Timeout(5.0))

    def auth_required(self) -> bool:
        """Whether the backend has an API key configured. Assumes so if it does not say."""
        status = self._request("GET", "/api/v1/status", timeout=httpx.Timeout(5.0))
        integrations = status.get("integrations")
        if not isinstance(integrations, dict):
            return True
        return bool(integrations.get("ingest_auth_required", True))

    def list_repos(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/v1/repos")["items"]

    def ingest_github(self, repo_url: str, ref: str | None = None) -> dict[str, Any]:
        body = {"repository": repo_url.strip(), "ref": (ref or "").strip() or None}
        return self._request("POST", "/api/v1/repos/ingest", json=body)

    def upload_zip(
        self, filename: str, data: bytes, repo_name: str | None = None
    ) -> dict[str, Any]:
        name = (repo_name or "").strip()
        return self._request(
            "POST",
            "/api/v1/repos/upload",
            files={"file": (filename, data, "application/zip")},
            data={"repo_name": name} if name else {},
        )

    def delete_repo(self, repo_id: int) -> dict[str, Any]:
        return self._request("DELETE", f"/api/v1/repos/{int(repo_id)}")

    def process_repo(self, repo_id: int) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/repos/{int(repo_id)}/process")

    def index_repo(self, repo_id: int) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/repos/{int(repo_id)}/index")

    def search_repo(
        self, repo_id: int, query: str, mode: str = "hybrid", top_k: int = 10
    ) -> dict[str, Any]:
        body = {"query": query, "mode": mode, "top_k": top_k}
        return self._request("POST", f"/api/v1/repos/{int(repo_id)}/search", json=body)

    def ask_repo(
        self,
        repo_id: int,
        question: str,
        *,
        conversation_history: list[dict[str, str]] | None = None,
        error_log: str | None = None,
        top_k: int = 8,
        search_mode: str = "hybrid",
        language: str | None = None,
        file_path_prefix: str | None = None,
        enable_multihop: bool = True,
    ) -> dict[str, Any]:
        """History is trimmed to what the API accepts: the latest turns, each bounded."""
        history = [
            {"role": turn["role"], "content": turn["content"][:_MAX_TURN_CHARS]}
            for turn in (conversation_history or [])[-_MAX_HISTORY_TURNS:]
        ]
        body = {
            "question": question,
            "conversation_history": history,
            "error_log": error_log or None,
            "top_k": top_k,
            "search_mode": search_mode,
            "language": language,
            "file_path_prefix": file_path_prefix,
            "enable_multihop": enable_multihop,
        }
        return self._request("POST", f"/api/v1/repos/{int(repo_id)}/ask", json=body)

    def learn_repo(self, repo_id: int) -> dict[str, Any]:
        return self._request("POST", f"/api/v1/repos/{int(repo_id)}/learn")

    def diagnose_ci(
        self,
        log_text: str,
        *,
        question: str | None = None,
        repository: str | None = None,
        commit_sha: str | None = None,
        diff: str | None = None,
        use_gemini: bool = True,
        top_k: int = 5,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"log_text": log_text, "use_gemini": use_gemini, "top_k": top_k}
        optional = {
            "question": question,
            "repository": repository,
            "commit_sha": commit_sha,
            "diff": diff,
        }
        body.update({key: value for key, value in optional.items() if value})
        return self._request("POST", "/api/v1/diagnose", json=body)

    # ------------------------------------------------------------------ transport

    def _request(
        self, method: str, path: str, *, timeout: httpx.Timeout = _TIMEOUT, **kwargs: Any
    ) -> Any:
        headers: dict[str, str] = {}
        if self._api_key:
            # httpx's own error for an unencodable header would quote the key.
            if not (self._api_key.isascii() and self._api_key.isprintable()):
                raise RepoGuideClientError(
                    0, "INVALID_API_KEY", "The API key contains unsupported characters."
                )
            headers[API_KEY_HEADER] = self._api_key
        try:
            if self._client is not None:
                response = self._client.request(method, path, headers=headers, **kwargs)
            else:
                url = httpx.URL(self.base_url)
                if url.scheme not in ("http", "https") or not url.host:
                    raise RepoGuideClientError(
                        0, "INVALID_BACKEND_URL", "The backend URL must be http(s)://host[:port]."
                    )
                with httpx.Client(
                    base_url=url,
                    transport=self._transport,
                    timeout=timeout,
                    # A local backend must never be reached (key and all) through a proxy.
                    trust_env=url.host not in _LOOPBACK_HOSTS,
                ) as http:
                    response = http.request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException:
            raise RepoGuideClientError(0, "TIMEOUT", "The backend did not answer in time.") from None
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            # The exception text is withheld: it can echo request details.
            raise RepoGuideClientError(
                0, "CONNECTION_ERROR", f"Could not reach the backend ({type(exc).__name__})."
            ) from None

        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.is_success and isinstance(payload, dict):
            return payload
        raise self._error(response.status_code, payload)

    def _error(self, status: int, payload: object) -> RepoGuideClientError:
        """Read both error shapes: ``{"error": {...}}`` and FastAPI's ``{"detail": ...}``."""
        code, message = f"HTTP_{status}", "The backend returned an unexpected response."
        if isinstance(payload, dict):
            error, detail = payload.get("error"), payload.get("detail")
            if isinstance(error, dict):
                code = str(error.get("code") or code)
                message = str(error.get("message") or message)
                details = error.get("details")
                problems = details.get("errors") if isinstance(details, dict) else None
                if isinstance(problems, list):
                    # Field and reason only: the rejected input is never repeated.
                    reasons = [
                        f"{'.'.join(map(str, p.get('loc', [])))}: {p.get('msg', '')}"
                        for p in problems
                        if isinstance(p, dict)
                    ]
                    message = " ".join([message, "; ".join(reasons)]).strip()
            elif isinstance(detail, str):
                message = detail
                code = {401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND"}.get(status, code)
        if self._api_key:
            code = code.replace(self._api_key, "***")
            message = message.replace(self._api_key, "***")
        return RepoGuideClientError(status, code, message)
