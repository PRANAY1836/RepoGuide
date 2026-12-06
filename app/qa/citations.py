"""Deterministic citation checks against the chunks retrieved for this request.

A verified citation proves the quoted text is where the model says it is. It does not prove
that the answer's reasoning follows from it.
"""

from __future__ import annotations

from pydantic import ValidationError

from app.indexing.service import SearchHit
from app.qa.models import GroundingStatus, RawCitation, VerifiedCitation


def _trim_lines(text: str) -> str:
    return "\n".join(line.strip() for line in text.split("\n"))


def _verify(citation: RawCitation, chunk: SearchHit) -> bool:
    if citation.file_path != chunk.file_path:
        return False
    if not chunk.start_line <= citation.start_line <= citation.end_line <= chunk.end_line:
        return False
    quote = _trim_lines(citation.quote).strip("\n")
    if not quote:
        return False
    lines = chunk.content.split("\n")
    cited = lines[citation.start_line - chunk.start_line : citation.end_line - chunk.start_line + 1]
    return quote in _trim_lines("\n".join(cited))


def verify_citations(
    raw: list[object], chunks: list[SearchHit], *, repo_id: int, commit_sha: str
) -> tuple[list[VerifiedCitation], int]:
    """Return ``(verified, dropped_count)``. Exact repeats are merged, not counted as dropped."""
    allowed = {
        c.chunk_id: c for c in chunks if c.repo_id == repo_id and c.commit_sha == commit_sha
    }
    verified: dict[tuple[str, int, int, str], VerifiedCitation] = {}
    dropped = 0
    for item in raw:
        try:
            citation = RawCitation.model_validate(item)
        except ValidationError:
            dropped += 1
            continue
        chunk = allowed.get(citation.chunk_id)
        if chunk is None or not _verify(citation, chunk):
            dropped += 1
            continue
        key = (citation.chunk_id, citation.start_line, citation.end_line, citation.quote)
        verified[key] = VerifiedCitation(
            chunk_id=chunk.chunk_id,
            file_path=chunk.file_path,
            symbol_name=chunk.symbol_name,
            start_line=citation.start_line,
            end_line=citation.end_line,
            commit_sha=chunk.commit_sha,
            quote=citation.quote,
        )
    return list(verified.values()), dropped


def grounding_status(
    retrieved: int, verified: int, dropped: int, gaps: list[str], *, general: bool = False
) -> GroundingStatus:
    """``general``: the reply carries general context. It only matters with nothing verified,
    and then never counts as grounding: it marks the reply as general knowledge instead."""
    if not verified:
        return "general_knowledge" if general else "insufficient_evidence"
    if not retrieved:
        return "insufficient_evidence"
    return "partially_grounded" if dropped or gaps else "grounded"
