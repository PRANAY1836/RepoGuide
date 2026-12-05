"""Index a processed repository and search it."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.errors import RepoGuideError
from app.indexing.embeddings import EmbeddingProvider
from app.indexing.search import bm25_ranking, fuse, vector_ranking
from app.indexing.store import IndexStore
from app.ingest.store import RepoStore

SearchMode = Literal["hybrid", "lexical", "semantic"]


class IndexSummary(BaseModel):
    repo_id: int
    commit_sha: str
    embedding_model: str
    total_chunks: int
    newly_embedded: int
    reused_cached: int


class SearchRequest(BaseModel):
    query: str = Field(..., max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    mode: SearchMode = "hybrid"
    language: str | None = Field(default=None, max_length=50)
    file_path_prefix: str | None = Field(default=None, max_length=1000)

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class SearchHit(BaseModel):
    chunk_id: str
    repo_id: int
    commit_sha: str
    file_path: str
    language: str
    symbol_name: str | None
    symbol_type: str
    start_line: int
    end_line: int
    content: str
    score: float = Field(description="Reciprocal Rank Fusion score; comparable within one query.")
    bm25_rank: int | None
    vector_rank: int | None
    matched_via: Literal["both", "lexical", "semantic", "relationship"]
    match_reasons: list[str]


class SearchResponse(BaseModel):
    repo_id: int
    query: str
    mode: SearchMode
    embedding_model: str | None
    hits: list[SearchHit]


def _require_repo(repo_id: int, repo_store: RepoStore) -> dict[str, object]:
    repo = repo_store.get_repo(repo_id)
    if repo is None:
        raise RepoGuideError("Repository not found.", code="REPOSITORY_NOT_FOUND", status_code=404)
    return repo


def _require_chunks(chunks: list[dict[str, object]]) -> None:
    if not chunks:
        raise RepoGuideError(
            "Repository has no processed chunks. Call POST /api/v1/repos/{repo_id}/process first.",
            code="REPOSITORY_NOT_PROCESSED",
            status_code=409,
        )


def index_repository(
    repo_id: int,
    provider: EmbeddingProvider,
    *,
    repo_store: RepoStore,
    index_store: IndexStore,
) -> IndexSummary:
    """Embed chunk contents that are not cached yet, then persist all vectors at once."""
    repo = _require_repo(repo_id, repo_store)
    chunks = index_store.load_chunks(repo_id)
    _require_chunks(chunks)
    model = provider.model_name
    cached = index_store.cached_hashes(repo_id, model)
    # Identical contents share a hash and are embedded once.
    pending = {
        str(c["content_hash"]): str(c["content"])
        for c in chunks
        if c["content_hash"] not in cached
    }
    vectors = provider.embed_documents(list(pending.values())) if pending else []
    index_store.save(repo_id, model, dict(zip(pending, vectors, strict=True)))
    return IndexSummary(
        repo_id=repo_id,
        commit_sha=str(repo["commit_sha"]),
        embedding_model=model,
        total_chunks=len(chunks),
        newly_embedded=len(pending),
        reused_cached=len(chunks) - len(pending),
    )


def search_repository(
    repo_id: int,
    query: str,
    top_k: int = 10,
    mode: SearchMode = "hybrid",
    language: str | None = None,
    file_path_prefix: str | None = None,
    *,
    repo_store: RepoStore,
    index_store: IndexStore,
    provider: EmbeddingProvider | None = None,
) -> SearchResponse:
    """Search one repository. ``provider`` is only needed for hybrid and semantic modes."""
    _require_repo(repo_id, repo_store)
    use_vectors = mode != "lexical"
    if use_vectors and provider is None:
        raise ValueError(f"{mode} search needs an embedding provider")
    model = provider.model_name if use_vectors and provider else None
    chunks = index_store.load_chunks(repo_id, model)
    _require_chunks(chunks)
    if use_vectors and any(c["vector_blob"] is None for c in chunks):
        raise _not_indexed()

    allowed = [
        i
        for i, c in enumerate(chunks)
        if (not language or c["language"] == language)
        and (not file_path_prefix or str(c["file_path"]).startswith(file_path_prefix))
    ]
    lexical = bm25_ranking(chunks, query, allowed) if mode != "semantic" else []
    semantic: list[int] = []
    similarities: dict[int, float] = {}
    if use_vectors and provider and allowed:
        query_vector = provider.embed_query(query)
        if any(len(chunks[i]["vector_blob"]) != 4 * len(query_vector) for i in allowed):
            raise _not_indexed()
        semantic, similarities = vector_ranking(chunks, query_vector, allowed)

    hits = fuse(chunks, query, lexical, semantic, similarities, top_k)
    return SearchResponse(
        repo_id=repo_id,
        query=query,
        mode=mode,
        embedding_model=model,
        hits=[SearchHit.model_validate(hit) for hit in hits],
    )


def _not_indexed() -> RepoGuideError:
    return RepoGuideError(
        "Repository is not fully indexed for the active embedding model. "
        "Call POST /api/v1/repos/{repo_id}/index, or search with mode=lexical.",
        code="REPOSITORY_NOT_INDEXED",
        status_code=409,
    )
