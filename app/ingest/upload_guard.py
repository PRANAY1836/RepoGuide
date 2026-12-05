"""Reject bad uploads before the multipart body is read.

FastAPI parses (and spools to disk) a whole multipart body before running route
dependencies, so authentication, rate limiting and the size cap must happen here.
"""

from __future__ import annotations

from collections.abc import Callable

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

UPLOAD_PATH = "/api/v1/repos/upload"
# Room for multipart boundaries, part headers and the repo_name field. The file itself is
# held to the exact archive cap by the ingest service.
MULTIPART_OVERHEAD_BYTES = 64 * 1024


class _BodyTooLarge(Exception):
    pass


class UploadGuardMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int,
        authorized: Callable[[str], bool],
        within_rate_limit: Callable[[str], bool],
    ) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.authorized = authorized
        self.within_rate_limit = within_rate_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and scope["path"].endswith(UPLOAD_PATH)
        ):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        if not self.authorized(headers.get("x-api-key", "")):
            response = JSONResponse({"detail": "Missing or invalid X-API-Key."}, status_code=401)
            await response(scope, receive, send)
            return
        client = scope.get("client")
        host = client[0] if client else "unknown"
        if not await run_in_threadpool(self.within_rate_limit, host):
            await self._error(
                scope, receive, send, 429, "INGEST_RATE_LIMITED", "Ingest rate limit exceeded."
            )
            return
        declared = headers.get("content-length", "")
        if declared.isdigit() and int(declared) > self.max_body_bytes:
            await self._too_large(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    exceeded = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            if not exceeded:  # drop whatever the app says about the truncated body
                await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not exceeded:
                raise
        if exceeded:
            await self._too_large(scope, receive, send)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._error(
            scope, receive, send, 413, "REPOSITORY_TOO_LARGE",
            f"Upload exceeds the {self.max_body_bytes} byte request limit.",
        )

    @staticmethod
    async def _error(
        scope: Scope, receive: Receive, send: Send, status: int, code: str, message: str
    ) -> None:
        request_id = scope.get("state", {}).get("request_id", "unknown")
        body = {"code": code, "message": message, "details": {}, "request_id": request_id}
        await JSONResponse({"error": body}, status_code=status)(scope, receive, send)
