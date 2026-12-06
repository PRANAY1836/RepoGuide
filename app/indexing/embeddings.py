"""Embedding providers: Gemini REST API, and a deterministic offline embedder."""

from __future__ import annotations

import hashlib
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

import httpx
import numpy as np

from app.config import Settings
from app.errors import RepoGuideError
from app.gemini_errors import gemini_error_detail
from app.indexing.bm25 import tokenize

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
BATCH_SIZE = 50
_MAX_ATTEMPTS = 3
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def normalize(vector: object) -> np.ndarray:
    """L2-normalized little-endian float32. Raises ValueError for unusable input."""
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("not a finite one-dimensional vector")
    norm = np.linalg.norm(array)
    if norm == 0:
        raise ValueError("zero vector")
    return (array / norm).astype("<f4")


class EmbeddingProvider(ABC):
    """Turns text into L2-normalized float32 vectors (returned as plain lists)."""

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbeddingProvider(EmbeddingProvider):
    """Hashed bag-of-tokens. Deterministic and offline, but NOT semantically meaningful."""

    DIMENSIONS = 256

    @property
    def model_name(self) -> str:
        return "local-hash-v1"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.DIMENSIONS)
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.DIMENSIONS
            vector[bucket] += 1.0 if digest[4] & 1 else -1.0
        if not vector.any():
            vector[0] = 1.0
        return normalize(vector).tolist()


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini ``batchEmbedContents``. The key travels only in the ``x-goog-api-key`` header.

    Over-long inputs are truncated by the API (``autoTruncate``).
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key.strip():
            raise _not_configured()
        self._api_key = api_key.strip()
        self._model = model.removeprefix("models/")
        self._transport = transport
        self._timeout = timeout_seconds
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"GeminiEmbeddingProvider(model={self._model!r})"

    @property
    def model_name(self) -> str:
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            for start in range(0, len(texts), BATCH_SIZE):
                vectors.extend(self._batch(client, texts[start : start + BATCH_SIZE], task_type))
        if len({len(v) for v in vectors}) > 1:
            raise _failed("Gemini returned vectors of differing sizes.")
        return vectors

    def _batch(self, client: httpx.Client, texts: list[str], task_type: str) -> list[list[float]]:
        model = f"models/{self._model}"
        payload = {
            "requests": [
                {
                    "model": model,
                    "content": {"parts": [{"text": text}]},
                    "embedContentConfig": {"taskType": task_type, "autoTruncate": True},
                }
                for text in texts
            ]
        }
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                response = client.post(
                    f"{GEMINI_BASE_URL}/{model}:batchEmbedContents",
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                )
            except Exception as exc:  # noqa: BLE001
                # Exception text can echo header values, so only the type is ever reported.
                logger.warning("Gemini embedding request failed: %s", exc.__class__.__name__)
                raise _failed(
                    f"Could not reach the Gemini embedding API ({exc.__class__.__name__})."
                ) from None
            if response.status_code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS:
                break
            self._sleep(2.0**attempt)
        if response.status_code != 200:
            # Only Google's status/reason codes are forwarded, never the body itself.
            detail = gemini_error_detail(response)
            logger.warning("Gemini embedding API returned HTTP %s%s", response.status_code, detail)
            raise _failed(f"Gemini embedding API returned HTTP {response.status_code}{detail}.")
        try:
            embeddings = response.json()["embeddings"]
            if len(embeddings) != len(texts):
                raise ValueError("count mismatch")
            return [normalize(item["values"]).tolist() for item in embeddings]
        except (KeyError, TypeError, ValueError):
            raise _failed("Gemini embedding API returned an unexpected response.") from None


def _not_configured() -> RepoGuideError:
    return RepoGuideError(
        "GEMINI_API_KEY is not set. Configure it, set EMBEDDING_PROVIDER=local, "
        "or search with mode=lexical.",
        code="EMBEDDING_NOT_CONFIGURED",
        status_code=503,
    )


def _failed(message: str) -> RepoGuideError:
    return RepoGuideError(message, code="EMBEDDING_FAILED", status_code=502)


def get_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """The configured provider. Never substitutes the local one for an unconfigured Gemini."""
    if settings.EMBEDDING_PROVIDER == "local":
        return LocalEmbeddingProvider()
    return GeminiEmbeddingProvider(settings.GEMINI_API_KEY, settings.EMBEDDING_MODEL)
