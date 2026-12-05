"""Ranking: BM25, exact cosine similarity and Reciprocal Rank Fusion.

Raw BM25 and cosine values are only ever used to order results; fusion works on ranks.
"""

from __future__ import annotations

import numpy as np

from app.indexing.bm25 import BM25, tokenize

RRF_K = 60
MIN_CANDIDATES = 50  # depth of each ranked list fed into fusion


def candidate_depth(top_k: int) -> int:
    return max(MIN_CANDIDATES, top_k * 5)


def _document(chunk: dict[str, object]) -> list[str]:
    return tokenize(f"{chunk['file_path']}\n{chunk['symbol_name'] or ''}\n{chunk['content']}")


def bm25_ranking(chunks: list[dict[str, object]], query: str, allowed: list[int]) -> list[int]:
    """Indexes of matching chunks, best first. Term statistics cover the whole repository."""
    terms = tokenize(query)
    if not terms:
        return []
    scores = BM25([_document(c) for c in chunks]).scores(terms)
    # ``chunks`` arrive in a fixed order, so the stable sort breaks ties deterministically.
    return sorted((i for i in allowed if scores[i] > 0), key=lambda i: -scores[i])


def vector_ranking(
    chunks: list[dict[str, object]], query_vector: list[float], allowed: list[int]
) -> tuple[list[int], dict[int, float]]:
    """Indexes ordered by exact cosine similarity, plus each similarity."""
    if not allowed:
        return [], {}
    query = np.asarray(query_vector, dtype=np.float32)
    matrix = np.stack([np.frombuffer(chunks[i]["vector_blob"], dtype="<f4") for i in allowed])
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    similarities = (matrix @ query) / np.where(norms == 0, 1.0, norms)
    order = np.argsort(-similarities, kind="stable")
    return (
        [allowed[i] for i in order],
        {allowed[i]: float(similarities[i]) for i in range(len(allowed))},
    )


def _reasons(
    chunk: dict[str, object],
    terms: set[str],
    bm25_rank: int | None,
    vector_rank: int | None,
    similarity: float | None,
) -> list[str]:
    reasons: list[str] = []
    if bm25_rank is not None:
        matched = sorted(terms & set(_document(chunk)))[:8]
        reasons.append(f"BM25 keyword match (rank {bm25_rank}): {', '.join(matched)}")
        for field, label in (("symbol_name", "symbol name"), ("file_path", "file path")):
            found = sorted(terms & set(tokenize(str(chunk[field] or ""))))[:8]
            if found:
                reasons.append(f"Query terms in {label}: {', '.join(found)}")
    if vector_rank is not None and similarity is not None:
        reasons.append(f"Vector similarity rank {vector_rank} (cosine {similarity:.3f})")
    return reasons


def fuse(
    chunks: list[dict[str, object]],
    query: str,
    lexical: list[int],
    semantic: list[int],
    similarities: dict[int, float],
    top_k: int,
) -> list[dict[str, object]]:
    """Reciprocal Rank Fusion of the two ranked lists, with provenance for each hit."""
    depth = candidate_depth(top_k)
    bm25_ranks = {index: rank for rank, index in enumerate(lexical[:depth], start=1)}
    vector_ranks = {index: rank for rank, index in enumerate(semantic[:depth], start=1)}
    scores: dict[int, float] = {}
    for ranks in (bm25_ranks, vector_ranks):
        for index, rank in ranks.items():
            scores[index] = scores.get(index, 0.0) + 1.0 / (RRF_K + rank)

    terms = set(tokenize(query))
    hits: list[dict[str, object]] = []
    for index in sorted(scores, key=lambda i: (-scores[i], i))[:top_k]:
        chunk = chunks[index]
        bm25_rank, vector_rank = bm25_ranks.get(index), vector_ranks.get(index)
        if bm25_rank and vector_rank:
            matched_via = "both"
        else:
            matched_via = "lexical" if bm25_rank else "semantic"
        hit = {k: v for k, v in chunk.items() if k not in ("vector_blob", "content_hash")}
        hit.update(
            score=scores[index],
            bm25_rank=bm25_rank,
            vector_rank=vector_rank,
            matched_via=matched_via,
            match_reasons=_reasons(
                chunk, terms, bm25_rank, vector_rank, similarities.get(index)
            ),
        )
        hits.append(hit)
    return hits
