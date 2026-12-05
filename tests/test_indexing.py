"""Embeddings, BM25, hybrid retrieval, persistence and the index/search API."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import RepoGuideError
from app.indexing.bm25 import BM25, tokenize
from app.indexing.embeddings import (
    GeminiEmbeddingProvider,
    LocalEmbeddingProvider,
    get_embedding_provider,
)
from app.indexing.service import index_repository, search_repository
from app.indexing.store import IndexStore
from app.ingest.service_types import IngestedFile, RepoMetadata
from app.ingest.store import RepoStore
from app.main import create_app
from app.processing.service import process_repository
from app.processing.store import ProcessingStore

KEY = "test-api-key"
GEMINI_KEY = "fake-gemini-secret-123"

AUTH = '''class AuthenticationService:
    def verify_password(self, user, password):
        return check_hash(user.hash, password)
'''
BILLING = '''def compute_invoice_total(items):
    return sum(item.price for item in items)
'''
OTHER = '''def verify_password_other_repo(password):
    return password
'''


class CountingProvider(LocalEmbeddingProvider):
    def __init__(self) -> None:
        self.document_calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(texts)
        return super().embed_documents(texts)


class Stores:
    def __init__(self, directory: Path) -> None:
        self.db = directory / "repos.db"
        self.repos = RepoStore(self.db)
        self.processing = ProcessingStore(self.db)
        self.index = IndexStore(self.db)

    def add(self, name: str, files: dict[str, str], process: bool = True) -> int:
        ingested = [
            IngestedFile(
                path=path, language=None, size_bytes=len(text), line_count=text.count("\n"),
                sha256=hashlib.sha256(text.encode()).hexdigest(), content=text,
            )
            for path, text in files.items()
        ]
        sha = hashlib.sha1(name.encode()).hexdigest()
        repo_id, _ = self.repos.save_snapshot(
            RepoMetadata(full_name=name), sha, None, ingested, []
        )
        if process:
            process_repository(repo_id, self.repos, self.processing)
        return repo_id

    def do_index(self, repo_id: int, provider=None):
        return index_repository(
            repo_id, provider or LocalEmbeddingProvider(),
            repo_store=self.repos, index_store=self.index,
        )

    def search(self, repo_id: int, query: str, mode: str = "hybrid", **kwargs):
        provider = None if mode == "lexical" else LocalEmbeddingProvider()
        return search_repository(
            repo_id, query, mode=mode, provider=provider,
            repo_store=self.repos, index_store=self.index, **kwargs,
        )

    def embeddings(self, repo_id: int) -> int:
        with closing(sqlite3.connect(self.db)) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM repo_chunk_embeddings WHERE repo_id = ?", (repo_id,)
            ).fetchone()[0]


@pytest.fixture
def stores(tmp_path: Path) -> Stores:
    return Stores(tmp_path)


def sample(stores: Stores) -> int:
    return stores.add(
        "o/a",
        {
            "src/auth/service.py": AUTH,
            "src/billing.py": BILLING,
            "docs/notes.md": "# Notes\nunrelated words\n",
        },
    )


def expect_error(code: str, call) -> RepoGuideError:
    with pytest.raises(RepoGuideError) as caught:
        call()
    assert caught.value.code == code
    return caught.value


# ---------------------------------------------------------------- tokenizer / BM25


def test_tokenizer_splits_identifiers_and_paths() -> None:
    assert tokenize("AuthenticationService") == [
        "authenticationservice", "authentication", "service"
    ]
    assert tokenize("verify_password") == ["verify_password", "verify", "password"]
    assert tokenize("src/auth/oauth_client.py") == [
        "src", "auth", "oauth_client", "oauth", "client", "py"
    ]
    assert {"httpserver2", "http", "server", "2"} <= set(tokenize("HTTPServer2"))
    assert {"authservice.login", "login"} & set(tokenize("AuthService.login")) == {"login"}
    assert tokenize("café ___ " + "x" * 500) == ["café"]


def test_bm25_prefers_rarer_and_denser_matches() -> None:
    scores = BM25([["a", "rare"], ["a"], ["a", "x", "y", "z"]]).scores(["a", "rare"])
    assert scores[0] > scores[1] > scores[2] > 0
    assert BM25([]).scores(["a"]) == []


# ---------------------------------------------------------------- Gemini provider


def gemini(handler) -> GeminiEmbeddingProvider:
    return GeminiEmbeddingProvider(
        GEMINI_KEY, transport=httpx.MockTransport(handler), sleep=lambda _s: None
    )


def test_gemini_header_batching_and_normalization() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        count = len(json.loads(request.content)["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0]}] * count})

    provider = gemini(handler)
    vectors = provider.embed_documents([f"t{i}" for i in range(120)])
    assert [len(json.loads(r.content)["requests"]) for r in seen] == [50, 50, 20]
    assert len(vectors) == 120
    assert np.allclose(vectors[0], [0.6, 0.8])
    for request in seen:
        assert request.headers["x-goog-api-key"] == GEMINI_KEY
        assert GEMINI_KEY not in str(request.url) and not request.url.query
        assert request.url.path.endswith("/models/gemini-embedding-001:batchEmbedContents")

    provider.embed_query("q")
    config = json.loads(seen[-1].content)["requests"][0]["embedContentConfig"]
    assert config["taskType"] == "RETRIEVAL_QUERY"
    assert GEMINI_KEY not in repr(provider)


def _status(code: int):
    return lambda _r: httpx.Response(code, text=f"bad key {GEMINI_KEY}")


def _raises(_request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(f"failed with {GEMINI_KEY}")


@pytest.mark.parametrize(
    "handler",
    [
        _status(400),
        _status(500),
        _raises,
        lambda _r: httpx.Response(200, text="not json"),
        lambda _r: httpx.Response(200, json={"embeddings": []}),
        lambda _r: httpx.Response(200, json={"embeddings": [{"values": [0.0, 0.0]}]}),
    ],
)
def test_gemini_failures_are_sanitized(handler, caplog: pytest.LogCaptureFixture) -> None:
    error = expect_error("EMBEDDING_FAILED", lambda: gemini(handler).embed_query("q"))
    assert GEMINI_KEY not in f"{error.message} {error.details} {caplog.text}"
    assert error.__cause__ is None


def test_gemini_retries_rate_limits() -> None:
    responses = [429, 200]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(responses.pop(0), json={"embeddings": [{"values": [1.0]}]})

    assert gemini(handler).embed_query("q") == [1.0]
    assert responses == []


def test_missing_gemini_key_never_falls_back_to_local() -> None:
    settings = Settings(EMBEDDING_PROVIDER="gemini", GEMINI_API_KEY="  ")
    expect_error("EMBEDDING_NOT_CONFIGURED", lambda: get_embedding_provider(settings))
    local = get_embedding_provider(Settings(EMBEDDING_PROVIDER="local"))
    assert isinstance(local, LocalEmbeddingProvider)


def test_local_provider_is_deterministic_and_normalized() -> None:
    provider = LocalEmbeddingProvider()
    first, second = provider.embed_documents(["verify password", ""])
    assert first == provider.embed_query("verify password")
    assert np.isclose(np.linalg.norm(first), 1) and np.isclose(np.linalg.norm(second), 1)


# ---------------------------------------------------------------- indexing / search


def test_second_index_reuses_everything_without_provider_calls(stores: Stores) -> None:
    repo_id = sample(stores)
    provider = CountingProvider()
    first = stores.do_index(repo_id, provider)
    assert first.newly_embedded == first.total_chunks > 0 and first.reused_cached == 0
    provider.document_calls.clear()
    second = stores.do_index(repo_id, provider)
    assert provider.document_calls == []
    assert (second.newly_embedded, second.reused_cached) == (0, first.total_chunks)
    assert stores.embeddings(repo_id) == first.total_chunks


def test_reprocessing_keeps_the_embedding_cache(stores: Stores) -> None:
    repo_id = sample(stores)
    total = stores.do_index(repo_id).total_chunks
    process_repository(repo_id, stores.repos, stores.processing)
    assert stores.embeddings(repo_id) == total
    provider = CountingProvider()
    assert stores.do_index(repo_id, provider).newly_embedded == 0
    assert provider.document_calls == []


def test_only_changed_content_is_embedded(stores: Stores) -> None:
    repo_id = sample(stores)
    stores.do_index(repo_id)
    sha = str(stores.repos.get_repo(repo_id)["commit_sha"])
    changed = BILLING.replace("price", "cost")
    files = [
        IngestedFile("src/auth/service.py", None, 1, 3, "x", AUTH),
        IngestedFile("src/billing.py", None, 1, 2, "y", changed),
    ]
    stores.repos.save_snapshot(RepoMetadata(full_name="o/a"), sha, None, files, [])
    process_repository(repo_id, stores.repos, stores.processing)
    provider = CountingProvider()
    summary = stores.do_index(repo_id, provider)
    assert summary.newly_embedded == 1
    assert provider.document_calls == [[changed.rstrip("\n")]]
    assert stores.embeddings(repo_id) == summary.total_chunks  # removed chunks are gone


def test_identical_contents_are_embedded_once(stores: Stores) -> None:
    repo_id = stores.add("o/dup", {"a.py": BILLING, "b.py": BILLING})
    summary = stores.do_index(repo_id)
    assert (summary.total_chunks, summary.newly_embedded, summary.reused_cached) == (2, 1, 1)
    assert stores.embeddings(repo_id) == 2


def test_provider_failure_persists_nothing(stores: Stores) -> None:
    repo_id = sample(stores)

    class Broken(LocalEmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RepoGuideError("boom", code="EMBEDDING_FAILED", status_code=502)

    expect_error("EMBEDDING_FAILED", lambda: stores.do_index(repo_id, Broken()))
    assert stores.embeddings(repo_id) == 0


def test_hybrid_fuses_ranks_and_explains_hits(stores: Stores) -> None:
    repo_id = sample(stores)
    stores.do_index(repo_id)
    response = stores.search(repo_id, "verify password")
    assert response.embedding_model == "local-hash-v1"
    top = response.hits[0]
    assert top.symbol_name == "AuthenticationService.verify_password"
    assert top.matched_via == "both"
    assert top.score == pytest.approx(1 / (60 + top.bm25_rank) + 1 / (60 + top.vector_rank))
    reasons = " | ".join(top.match_reasons)
    assert "BM25" in reasons and "symbol name" in reasons and "Vector similarity" in reasons
    assert [h.score for h in response.hits] == sorted(
        (h.score for h in response.hits), reverse=True
    )
    unmatched = [h for h in response.hits if h.file_path == "docs/notes.md"]
    assert unmatched[0].matched_via == "semantic" and unmatched[0].bm25_rank is None
    lines = AUTH.split("\n")
    assert top.content == "\n".join(lines[top.start_line - 1 : top.end_line])
    assert len(top.chunk_id) == 64 and len(top.commit_sha) == 40


def test_lexical_and_semantic_modes_and_filters(stores: Stores) -> None:
    repo_id = sample(stores)
    lexical = stores.search(repo_id, "invoice total", mode="lexical")  # nothing embedded
    assert lexical.embedding_model is None
    assert lexical.hits[0].file_path == "src/billing.py"
    assert {(h.matched_via, h.vector_rank) for h in lexical.hits} == {("lexical", None)}
    assert stores.search(repo_id, "zzznomatch", mode="lexical").hits == []

    expect_error("REPOSITORY_NOT_INDEXED", lambda: stores.search(repo_id, "invoice"))
    stores.do_index(repo_id)
    semantic = stores.search(repo_id, "invoice total", mode="semantic")
    assert {(h.matched_via, h.bm25_rank) for h in semantic.hits} == {("semantic", None)}
    assert [h.vector_rank for h in semantic.hits] == list(range(1, len(semantic.hits) + 1))

    by_language = stores.search(repo_id, "notes", language="markdown")
    assert {h.language for h in by_language.hits} == {"markdown"}
    by_prefix = stores.search(repo_id, "password", file_path_prefix="src/auth/")
    assert {h.file_path for h in by_prefix.hits} == {"src/auth/service.py"}
    assert stores.search(repo_id, "password", language="go").hits == []
    assert len(stores.search(repo_id, "password", top_k=1).hits) == 1


def test_isolation_cascade_and_persistence(tmp_path: Path) -> None:
    stores = Stores(tmp_path)
    a = sample(stores)
    b = stores.add("o/b", {"other.py": OTHER, "same.py": BILLING})
    stores.do_index(a)
    provider = CountingProvider()
    stores.do_index(b, provider)
    assert len(provider.document_calls[0]) == 2  # no cache sharing across repositories

    restarted = Stores(tmp_path)
    assert restarted.do_index(a, CountingProvider()).newly_embedded == 0
    for mode in ("hybrid", "lexical", "semantic"):
        hits = restarted.search(a, "verify password other repo", mode=mode, top_k=50).hits
        assert hits and {h.repo_id for h in hits} == {a}
        assert "other.py" not in {h.file_path for h in hits}

    kept = restarted.embeddings(b)
    assert restarted.embeddings(a) > 0 and kept > 0
    assert restarted.repos.delete_repo(a)
    assert restarted.embeddings(a) == 0
    assert restarted.embeddings(b) == kept
    assert restarted.search(b, "verify password").hits[0].repo_id == b


def test_unknown_and_unprocessed_repositories(stores: Stores) -> None:
    expect_error("REPOSITORY_NOT_FOUND", lambda: stores.do_index(999))
    expect_error("REPOSITORY_NOT_FOUND", lambda: stores.search(999, "x"))
    repo_id = stores.add("o/raw", {"a.py": BILLING}, process=False)
    expect_error("REPOSITORY_NOT_PROCESSED", lambda: stores.do_index(repo_id))
    expect_error("REPOSITORY_NOT_PROCESSED", lambda: stores.search(repo_id, "x", mode="lexical"))


# ---------------------------------------------------------------- API


def make_client(
    tmp_path: Path, key: str = "", provider: str = "local"
) -> tuple[TestClient, Stores]:
    settings = Settings(
        APP_ENV="test", INGEST_API_KEY=key, DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "app.db", EMBEDDING_PROVIDER=provider, GEMINI_API_KEY="",
    )
    client = TestClient(create_app(settings_override=settings))
    return client, Stores(tmp_path)


def test_api_index_search_and_validation(tmp_path: Path) -> None:
    client, stores = make_client(tmp_path)
    base = f"/api/v1/repos/{sample(stores)}"
    summary = client.post(f"{base}/index").json()
    assert summary["newly_embedded"] == summary["total_chunks"] > 0
    assert client.post(f"{base}/index").json()["reused_cached"] == summary["total_chunks"]
    body = client.post(f"{base}/search", json={"query": "verify password"}).json()
    assert body["mode"] == "hybrid" and body["hits"][0]["matched_via"] == "both"
    assert "vector_blob" not in body["hits"][0]

    for bad in (
        {}, {"query": ""}, {"query": "   "}, {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 51}, {"query": "x", "mode": "fuzzy"}, {"query": "x" * 2001},
    ):
        assert client.post(f"{base}/search", json=bad).status_code == 422, bad


def test_api_without_gemini_key(tmp_path: Path) -> None:
    client, stores = make_client(tmp_path, provider="gemini")
    repo_id = sample(stores)
    base = f"/api/v1/repos/{repo_id}"
    for response in (
        client.post(f"{base}/index"),
        client.post(f"{base}/search", json={"query": "password"}),
        client.post(f"{base}/search", json={"query": "password", "mode": "semantic"}),
    ):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "EMBEDDING_NOT_CONFIGURED"
    lexical = client.post(f"{base}/search", json={"query": "password", "mode": "lexical"})
    assert lexical.status_code == 200 and lexical.json()["hits"]
    assert stores.embeddings(repo_id) == 0


@pytest.mark.parametrize("route", ["index", "search"])
def test_api_auth_unknown_and_unprocessed(tmp_path: Path, route: str) -> None:
    client, stores = make_client(tmp_path, key=KEY)
    repo_id = stores.add("o/raw", {"a.py": BILLING}, process=False)
    url = f"/api/v1/repos/{repo_id}/{route}"
    body = {"query": "x"}
    headers = {"X-API-Key": KEY}
    assert client.post(url, json=body).status_code == 401
    assert client.post(url, json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    unprocessed = client.post(url, json=body, headers=headers)
    assert unprocessed.status_code == 409
    assert unprocessed.json()["error"]["code"] == "REPOSITORY_NOT_PROCESSED"
    missing = client.post(f"/api/v1/repos/999/{route}", json=body, headers=headers)
    assert missing.status_code == 404
