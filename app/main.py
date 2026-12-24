"""FastAPI application entrypoint for RepoGuide."""

from __future__ import annotations

import hmac
import logging
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.agent.workflow import run_agentic_investigation
from app.config import Settings, get_settings
from app.diagnosis import diagnose_full
from app.gemini_errors import key_fingerprint
from app.errors import (
    RepoGuideError,
    PayloadTooLargeError,
    register_exception_handlers,
)
from app.github.client import GitHubClient
from app.graph.graph_store import GraphEdge, GraphEntity, GraphStore
from app.hybrid_rag import run_hybrid_retrieval
from app.indexing.embeddings import get_embedding_provider
from app.indexing.service import (
    IndexSummary,
    SearchRequest,
    SearchResponse,
    index_repository,
    search_repository,
)
from app.indexing.store import IndexStore
from app.ingest.errors import IngestError
from app.ingest.filters import IngestLimits
from app.ingest.schemas import IngestRequest, IngestSummary
from app.ingest.service import ingest_repository, ingest_upload
from app.ingest.store import RepoStore
from app.ingest.upload_guard import (
    MULTIPART_OVERHEAD_BYTES,
    UPLOAD_PATH,
    UploadGuardMiddleware,
)
from app.logging_config import configure_logging
from app.models import (
    DiagnoseRequest,
    DiagnoseResponse,
    HealthResponse,
    ReadinessResponse,
    RetrievalInspectRequest,
    RetrievalInspectResponse,
)
from app.processing.service import ProcessingSummary, process_repository
from app.processing.store import ProcessingStore
from app.qa.learning import learn_repository
from app.qa.llm import GeminiAnswerProvider
from app.qa.models import AskRequest, AskResponse, LearnResponse
from app.qa.service import ask_repository
from app.security.demo_quota import DemoQuota
from app.security.rate_limiter import SQLiteRateLimiter
from app.storage import InvestigationStore

# First path segments the UI fallback never answers, so API clients always get JSON errors.
RESERVED_PREFIXES = frozenset(
    {"api", "assets", "health", "ready", "docs", "redoc", "openapi.json", "diagnose"}
)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the RepoGuide FastAPI application."""
    settings = settings_override or get_settings()
    if (
        settings.APP_ENV == "production"
        and not settings.INGEST_API_KEY.strip()
        and not settings.PUBLIC_DEMO_MODE
    ):
        raise RuntimeError(
            "INGEST_API_KEY must be set to a non-empty value when APP_ENV=production; "
            "refusing to start with unauthenticated repository endpoints. "
            "(PUBLIC_DEMO_MODE=true opens them on purpose, with demo limits.)"
        )
    configure_logging(settings.LOG_LEVEL)
    # Lets an operator confirm which key a deployment loaded without the key being logged.
    logging.getLogger(__name__).info(
        "GEMINI_API_KEY %s; GEMINI_MODEL=%s",
        key_fingerprint(settings.GEMINI_API_KEY),
        settings.GEMINI_MODEL,
    )
    if settings.PUBLIC_DEMO_MODE:
        logging.getLogger(__name__).warning(
            "PUBLIC_DEMO_MODE is on: repository routes need no API key. AI requests are capped "
            "at %d per UTC day and %d per client per hour.",
            settings.DEMO_LLM_DAILY_LIMIT,
            settings.DEMO_LLM_HOURLY_LIMIT,
        )
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = InvestigationStore(settings.SQLITE_DB_PATH)
    graph_store = GraphStore(settings.DATA_DIR / "graph.db")
    github_client = GitHubClient(token=settings.GITHUB_TOKEN)
    repo_store = RepoStore(settings.DATA_DIR / "repos.db")
    processing_store = ProcessingStore(settings.DATA_DIR / "repos.db")
    index_store = IndexStore(settings.DATA_DIR / "repos.db")
    ingest_limiter = SQLiteRateLimiter(
        settings.DATA_DIR / "ingest_limits.db",
        max_requests=settings.INGEST_RATE_LIMIT,
        window_seconds=900,
    )

    repo_limiter = SQLiteRateLimiter(
        settings.DATA_DIR / "ingest_limits.db",
        max_requests=settings.REPO_RATE_LIMIT,
        window_seconds=900,
    )

    demo_quota = DemoQuota(
        settings.DATA_DIR / "ingest_limits.db",
        hourly_per_client=settings.DEMO_LLM_HOURLY_LIMIT,
        daily_total=settings.DEMO_LLM_DAILY_LIMIT,
    )

    upload_limits = IngestLimits()

    def key_is_valid(supplied: str) -> bool:
        expected = settings.INGEST_API_KEY.strip()
        if not expected:
            return True
        return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))

    def access_allowed(supplied: str) -> bool:
        return settings.PUBLIC_DEMO_MODE or key_is_valid(supplied)

    def require_repo_access(request: Request) -> None:
        """Require ``X-API-Key`` when INGEST_API_KEY is configured, except in the public demo."""
        if not access_allowed(request.headers.get("X-API-Key", "")):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key.")

    repo_access = [Depends(require_repo_access)]

    def is_demo_visitor(request: Request) -> bool:
        """In demo mode, anyone without the configured key; with none configured, everyone."""
        return settings.PUBLIC_DEMO_MODE and not (
            settings.INGEST_API_KEY.strip()
            and key_is_valid(request.headers.get("X-API-Key", ""))
        )

    def refuse_demo_visitors(request: Request) -> None:
        if is_demo_visitor(request):
            raise HTTPException(
                status_code=403,
                detail="This route needs the operator's X-API-Key in public demo mode.",
            )

    # For routes that destroy or write shared data, expose other people's logs, or use
    # GITHUB_TOKEN: they stay closed to demo visitors, even when no key is configured.
    operator_access = [*repo_access, Depends(refuse_demo_visitors)]

    def spend_demo_quota(request: Request) -> None:
        """Count one Gemini-backed request in demo mode; 429 once a cap is reached.

        Routes call this after their own validation, so a 404 or 422 uses no allowance.
        """
        if not settings.PUBLIC_DEMO_MODE:
            return
        refused = demo_quota.spend(request.client.host if request.client else "unknown")
        if refused == "daily":
            raise RepoGuideError(
                f"The public demo has used all {settings.DEMO_LLM_DAILY_LIMIT} of today's AI "
                "requests. The limit resets at 00:00 UTC.",
                code="DEMO_DAILY_LIMIT_REACHED",
                status_code=429,
            )
        if refused == "hourly":
            raise RepoGuideError(
                f"The public demo allows {settings.DEMO_LLM_HOURLY_LIMIT} AI requests per "
                "visitor per hour. Please try again later.",
                code="DEMO_HOURLY_LIMIT_REACHED",
                status_code=429,
            )

    def limit_repo_work(request: Request) -> None:
        """One allowance per client for the routes that cost CPU time or model quota."""
        host = request.client.host if request.client else "unknown"
        allowed, _remaining = repo_limiter.check_rate_limit(f"repo:{host}")
        if not allowed:
            raise RepoGuideError(
                f"Rate limit of {settings.REPO_RATE_LIMIT} repository operations per "
                "15 minutes exceeded.",
                code="REPO_RATE_LIMITED",
                status_code=429,
            )

    # Order matters: an unauthenticated request is refused before it uses any allowance.
    limited_repo_access = [*repo_access, Depends(limit_repo_work)]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
        yield

    app = FastAPI(
        title=settings.APP_NAME,
        description="Evidence-grounded CI failure intelligence platform.",
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    # Added first so it is innermost: its rejections still get CORS and security headers.
    app.add_middleware(
        UploadGuardMiddleware,
        max_body_bytes=upload_limits.max_zip_bytes + MULTIPART_OVERHEAD_BYTES,
        authorized=access_allowed,
        within_rate_limit=lambda host: ingest_limiter.check_rate_limit(f"ingest:{host}")[0],
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID", "X-API-Key"],
    )

    @app.middleware("http")
    async def security_and_limits_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id

        content_length = request.headers.get("content-length")
        # Archive uploads have their own, larger cap (see UploadGuardMiddleware).
        is_upload = request.url.path.endswith(UPLOAD_PATH)
        if not is_upload and content_length and content_length.isdigit():
            actual_bytes = int(content_length)
            if actual_bytes > settings.MAX_UPLOAD_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "PAYLOAD_TOO_LARGE",
                            "message": f"Request body ({actual_bytes} bytes) exceeds limit of {settings.MAX_UPLOAD_BYTES} bytes.",
                            "details": {
                                "max_upload_bytes": settings.MAX_UPLOAD_BYTES,
                                "actual_bytes": actual_bytes,
                            },
                            "request_id": request_id,
                        }
                    },
                )

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    register_exception_handlers(app)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="repoguide",
            version=app.version,
            public_demo_mode=settings.PUBLIC_DEMO_MODE,
        )

    @app.get("/ready", response_model=ReadinessResponse, tags=["system"])
    def readiness_check() -> ReadinessResponse:
        checks = {
            "dense_semantic_retriever": settings.ENABLE_DENSE_RETRIEVAL,
            "sparse_bm25_retriever": True,
            "rrf_fusion": True,
            "reranker": settings.ENABLE_RERANKER,
            "sqlite_store": settings.SQLITE_DB_PATH.exists(),
            "graph_store": (settings.DATA_DIR / "graph.db").exists(),
        }
        return ReadinessResponse(
            status="ready" if all(checks.values()) else "degraded",
            checks=checks,
            details=settings.safe_diagnostic_summary(),
        )

    @app.get("/api/v1/status", tags=["system"])
    def system_status() -> dict[str, object]:
        return settings.safe_diagnostic_summary()

    # Diagnosis, retrieval inspection and investigation can spend Gemini quota and write
    # investigation history, so they need the key like the repository routes.
    @app.post(
        "/diagnose", response_model=DiagnoseResponse, tags=["diagnosis"], dependencies=repo_access
    )
    @app.post(
        "/api/v1/diagnose",
        response_model=DiagnoseResponse,
        tags=["diagnosis"],
        dependencies=repo_access,
    )
    def diagnose_endpoint(request: DiagnoseRequest, http_request: Request) -> DiagnoseResponse:
        raw_log = request.log or request.log_text or ""
        encoded_len = len(raw_log.encode("utf-8"))
        if encoded_len > settings.MAX_UPLOAD_BYTES:
            raise PayloadTooLargeError(
                max_bytes=settings.MAX_UPLOAD_BYTES, actual_bytes=encoded_len
            )
        spend_demo_quota(http_request)
        result = diagnose_full(request, settings=settings)
        return store.save_investigation(result)

    @app.post(
        "/api/v1/retrieval/inspect",
        response_model=RetrievalInspectResponse,
        tags=["retrieval"],
        dependencies=repo_access,
    )
    def inspect_retrieval_endpoint(
        request: RetrievalInspectRequest,
    ) -> RetrievalInspectResponse:
        encoded_len = len(request.log_text.encode("utf-8"))
        if encoded_len > settings.MAX_UPLOAD_BYTES:
            raise PayloadTooLargeError(
                max_bytes=settings.MAX_UPLOAD_BYTES, actual_bytes=encoded_len
            )
        inspection, _inj = run_hybrid_retrieval(request)
        return inspection

    @app.post("/api/v1/agent/investigate", tags=["agent"], dependencies=repo_access)
    def agent_investigate_endpoint(request: DiagnoseRequest) -> dict[str, object]:
        raw_log = request.log or request.log_text or ""
        state = run_agentic_investigation(
            log_text=raw_log,
            question=request.question,
            diff=request.diff,
            repository=request.repository,
            commit_sha=request.commit_sha,
            max_retries=settings.MAX_AGENT_RETRIES,
        )
        return {
            "query": state.query,
            "sufficiency": state.sufficiency,
            "reformulation_count": state.reformulation_count,
            "execution_trace": state.execution_trace,
            "retrieved_chunks_count": len(state.retrieved_chunks),
            "retrieved_chunks": [c.model_dump() for c in state.retrieved_chunks],
        }

    @app.get("/api/v1/github/diff", tags=["github"], dependencies=operator_access)
    def get_github_diff(repo: str, commit: str, http_request: Request) -> dict[str, str]:
        client_host = http_request.client.host if http_request.client else "unknown"
        allowed, _remaining = ingest_limiter.check_rate_limit(f"diff:{client_host}")
        if not allowed:
            raise RepoGuideError(
                f"Diff rate limit of {settings.INGEST_RATE_LIMIT} per 15 minutes exceeded.",
                code="DIFF_RATE_LIMITED",
                status_code=429,
            )
        try:
            diff_text = github_client.fetch_commit_diff(repo, commit)
            return {"repository": repo, "commit_sha": commit, "diff": diff_text}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post(
        "/api/v1/repos/ingest",
        response_model=IngestSummary,
        tags=["repos"],
        dependencies=repo_access,
    )
    def ingest_repo_endpoint(request: IngestRequest, http_request: Request) -> IngestSummary:
        client_host = http_request.client.host if http_request.client else "unknown"
        allowed, _remaining = ingest_limiter.check_rate_limit(f"ingest:{client_host}")
        if not allowed:
            raise IngestError(
                f"Ingest rate limit of {settings.INGEST_RATE_LIMIT} per 15 minutes exceeded.",
                code="INGEST_RATE_LIMITED",
                status_code=429,
            )
        use_token = settings.DEMO_USE_GITHUB_TOKEN or not is_demo_visitor(http_request)
        return ingest_repository(
            request.repository,
            request.ref,
            store=repo_store,
            token=settings.GITHUB_TOKEN if use_token else None,
            max_snapshots=settings.INGEST_MAX_SNAPSHOTS,
            # Visitors can read every stored snapshot, so the key does not lift this in demo mode.
            public_only=settings.PUBLIC_DEMO_MODE,
        )

    # Rate limiting for this route happens in UploadGuardMiddleware, before the body is read.
    @app.post(UPLOAD_PATH, response_model=IngestSummary, tags=["repos"], dependencies=repo_access)
    def upload_repo_endpoint(
        file: UploadFile = File(...),
        repo_name: str | None = Form(default=None, max_length=200),
    ) -> IngestSummary:
        return ingest_upload(
            file.file,
            file.filename,
            repo_name,
            store=repo_store,
            limits=upload_limits,
            max_snapshots=settings.INGEST_MAX_SNAPSHOTS,
        )

    @app.get("/api/v1/repos", tags=["repos"], dependencies=repo_access)
    def list_repos_endpoint() -> dict[str, object]:
        return {"items": repo_store.list_repos()}

    @app.get("/api/v1/repos/{repo_id}/files", tags=["repos"], dependencies=repo_access)
    def list_repo_files_endpoint(repo_id: int) -> dict[str, object]:
        repo = repo_store.get_repo(repo_id)
        if repo is None:
            raise HTTPException(status_code=404, detail="Repository not found.")
        return {
            "repo": repo,
            "files": repo_store.list_files(repo_id),
            "skipped": repo_store.list_skipped(repo_id),
        }

    @app.delete("/api/v1/repos/{repo_id}", tags=["repos"], dependencies=operator_access)
    def delete_repo_endpoint(repo_id: int) -> dict[str, object]:
        if not repo_store.delete_repo(repo_id):
            raise HTTPException(status_code=404, detail="Repository not found.")
        return {"status": "deleted", "repo_id": repo_id}

    def require_repo(repo_id: int) -> None:
        if repo_store.get_repo(repo_id) is None:
            raise HTTPException(status_code=404, detail="Repository not found.")

    @app.post(
        "/api/v1/repos/{repo_id}/process",
        response_model=ProcessingSummary,
        tags=["processing"],
        dependencies=limited_repo_access,
    )
    def process_repo_endpoint(repo_id: int) -> ProcessingSummary:
        require_repo(repo_id)
        return process_repository(repo_id, repo_store, processing_store)

    @app.get("/api/v1/repos/{repo_id}/chunks", tags=["processing"], dependencies=repo_access)
    def list_chunks_endpoint(
        repo_id: int,
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0, le=2**62),
        file_path: str | None = None,
        language: str | None = None,
        symbol_name: str | None = None,
    ) -> dict[str, object]:
        require_repo(repo_id)
        items, total = processing_store.list_chunks(
            repo_id, limit, offset, file_path, language, symbol_name
        )
        return {
            "repo_id": repo_id, "total": total, "limit": limit, "offset": offset, "items": items
        }

    @app.get(
        "/api/v1/repos/{repo_id}/relationships", tags=["processing"], dependencies=repo_access
    )
    def list_relationships_endpoint(
        repo_id: int,
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0, le=2**62),
        source_path: str | None = None,
    ) -> dict[str, object]:
        require_repo(repo_id)
        items, total = processing_store.list_relationships(repo_id, limit, offset, source_path)
        return {
            "repo_id": repo_id, "total": total, "limit": limit, "offset": offset, "items": items
        }

    @app.post(
        "/api/v1/repos/{repo_id}/index",
        response_model=IndexSummary,
        tags=["search"],
        dependencies=limited_repo_access,
    )
    def index_repo_endpoint(repo_id: int, http_request: Request) -> IndexSummary:
        require_repo(repo_id)
        spend_demo_quota(http_request)
        return index_repository(
            repo_id,
            get_embedding_provider(settings),
            repo_store=repo_store,
            index_store=index_store,
        )

    @app.post(
        "/api/v1/repos/{repo_id}/search",
        response_model=SearchResponse,
        tags=["search"],
        dependencies=limited_repo_access,  # semantic search spends embedding quota
    )
    def search_repo_endpoint(
        repo_id: int, request: SearchRequest, http_request: Request
    ) -> SearchResponse:
        require_repo(repo_id)
        # Lexical search must work with no embedding provider configured at all.
        provider = None if request.mode == "lexical" else get_embedding_provider(settings)
        if provider is not None:  # the query is embedded by Gemini
            spend_demo_quota(http_request)
        return search_repository(
            repo_id,
            **request.model_dump(),
            repo_store=repo_store,
            index_store=index_store,
            provider=provider,
        )

    @app.post(
        "/api/v1/repos/{repo_id}/ask",
        response_model=AskResponse,
        tags=["qa"],
        dependencies=limited_repo_access,
    )
    def ask_repo_endpoint(
        repo_id: int, request: AskRequest, http_request: Request
    ) -> AskResponse:
        require_repo(repo_id)
        spend_demo_quota(http_request)
        lexical = request.search_mode == "lexical"
        return ask_repository(
            repo_id,
            request,
            repo_store=repo_store,
            index_store=index_store,
            answer_provider=GeminiAnswerProvider(settings.GEMINI_API_KEY, settings.GEMINI_MODEL),
            embedding_provider=None if lexical else get_embedding_provider(settings),
        )

    @app.post(
        "/api/v1/repos/{repo_id}/learn",
        response_model=LearnResponse,
        tags=["qa"],
        dependencies=limited_repo_access,
    )
    def learn_repo_endpoint(repo_id: int, http_request: Request) -> LearnResponse:
        require_repo(repo_id)
        spend_demo_quota(http_request)
        return learn_repository(
            repo_id,
            repo_store=repo_store,
            processing_store=processing_store,
            index_store=index_store,
            answer_provider=GeminiAnswerProvider(settings.GEMINI_API_KEY, settings.GEMINI_MODEL),
        )

    @app.post("/api/v1/graph/entity", tags=["graph"], dependencies=operator_access)
    def add_graph_entity_endpoint(entity: GraphEntity) -> dict[str, str]:
        graph_store.add_entity(entity)
        return {"status": "success", "entity_id": entity.id}

    @app.post("/api/v1/graph/edge", tags=["graph"], dependencies=operator_access)
    def add_graph_edge_endpoint(edge: GraphEdge) -> dict[str, str]:
        graph_store.add_edge(edge)
        return {"status": "success"}

    @app.get(
        "/api/v1/graph/traverse/{entity_id}", tags=["graph"], dependencies=repo_access
    )
    def traverse_graph_endpoint(
        entity_id: str, max_hops: int = Query(2, ge=1, le=5)
    ) -> dict[str, object]:
        traversal = graph_store.multi_hop_query(entity_id, max_hops=max_hops)
        return {"start_entity_id": entity_id, "max_hops": max_hops, "traversal": traversal}

    @app.get("/api/v1/investigations", tags=["history"], dependencies=operator_access)
    def list_investigations(limit: int = 20) -> dict[str, object]:
        return {"items": store.list_investigations(limit=min(limit, 100))}

    @app.get(
        "/api/v1/investigations/{investigation_id}",
        response_model=DiagnoseResponse,
        tags=["history"],
        dependencies=operator_access,
    )
    def get_investigation(investigation_id: str) -> DiagnoseResponse:
        found = store.get_investigation(investigation_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Investigation not found.")
        return found

    # Registered last, so every API route above is matched first.
    mount_frontend(app, settings.FRONTEND_DIST_DIR)
    return app


def mount_frontend(app: FastAPI, dist_dir: Path) -> None:
    """Serve the built React UI from ``dist_dir`` when it has an index.html; else do nothing.

    Unknown paths get index.html (SPA fallback), except under RESERVED_PREFIXES, which keep
    FastAPI's JSON 404, and names with a file extension, which are missing files.
    """
    dist = dist_dir.resolve()
    index = dist / "index.html"
    if not index.is_file():
        return
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")
    no_cache = {"Cache-Control": "no-cache"}  # index.html names the hashed asset files

    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        return FileResponse(index, headers=no_cache)

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend_fallback(full_path: str) -> FileResponse:
        if full_path.split("/", 1)[0].lower() in RESERVED_PREFIXES:
            raise HTTPException(status_code=404, detail="Not Found")
        try:
            candidate = (dist / full_path).resolve()
            # is_relative_to also rejects absolute and drive paths, which replace dist entirely.
            found = candidate.is_relative_to(dist) and candidate.is_file()
        except (OSError, ValueError):  # e.g. an embedded NUL byte
            found = False
        if found:
            return FileResponse(candidate)  # e.g. a favicon at the top of dist/
        if "." in full_path.rsplit("/", 1)[-1]:
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(index, headers=no_cache)


app = create_app()