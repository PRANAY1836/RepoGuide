"""Retrieve evidence, ask the model, and verify what it cites."""

from __future__ import annotations

import logging
import re

from app.errors import RepoGuideError
from app.indexing.embeddings import EmbeddingProvider
from app.indexing.service import search_repository
from app.indexing.store import IndexStore
from app.ingest.store import RepoStore
from app.processing.store import ProcessingStore
from app.qa.citations import grounding_status, verify_citations
from app.qa.llm import AnswerProvider
from app.qa.models import AskRequest, AskResponse, EvidenceItem
from app.qa.multihop import (
    decompose,
    enrich_follow_up,
    expand_hits,
    fuse_hit_lists,
    resolve_repo_relationships,
)
from app.qa.prompts import ANSWER_SCHEMA, build_prompt

logger = logging.getLogger(__name__)

# Stands in for the model's answer whenever nothing in it could be verified but general
# context is available: unverified repository claims are never shown without a warning.
GENERAL_KNOWLEDGE_NOTE = (
    "No direct evidence in this repository; answered from general technical knowledge."
)
UNSUPPORTED_NOTE = "No citation could be verified; treat the answer as unsupported."

MAX_LOG_TERMS = 30
MAX_LOG_TERM_CHARS = 600

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_./\\-]{2,99}")
_FAILURE_LINE = re.compile(r"error|exception|fail|assert|traceback|panic|fatal", re.IGNORECASE)
# Identifier- or path-like: snake_case, dotted, slashed, camelCase or an *Error name.
_CODE_LIKE = re.compile(r"[_./\\]|[a-z][A-Z]|(?:Error|Exception)$")


def error_log_terms(log: str) -> str:
    """A short list of identifiers and paths from a log, failure lines first."""
    lines = log.splitlines()
    ordered = sorted(lines, key=lambda line: not _FAILURE_LINE.search(line))
    terms: dict[str, None] = {}
    length = 0
    for line in ordered:
        for found in _TOKEN.findall(line):
            term = found.replace("\\", "/").strip("./-")
            if term in terms or not _CODE_LIKE.search(term):
                continue
            length += len(term) + 1
            if len(terms) >= MAX_LOG_TERMS or length > MAX_LOG_TERM_CHARS:
                return " ".join(terms)
            terms[term] = None
    return " ".join(terms)


def ask_repository(
    repo_id: int,
    request: AskRequest,
    *,
    repo_store: RepoStore,
    index_store: IndexStore,
    answer_provider: AnswerProvider,
    embedding_provider: EmbeddingProvider | None = None,
) -> AskResponse:
    """Answer from one repository's retrieved chunks.

    Only verified citations ever support the answer. With no evidence the model is called only
    for optional general context, and the answer stays "insufficient_evidence" with no citations.
    """
    repo = repo_store.get_repo(repo_id)
    if repo is None:
        raise RepoGuideError("Repository not found.", code="REPOSITORY_NOT_FOUND", status_code=404)
    commit_sha = str(repo["commit_sha"])

    multihop = request.enable_multihop
    query = request.question
    if multihop:
        query = enrich_follow_up(query, request.conversation_history)
    rewritten = query != request.question
    sub_queries = decompose(request.question) if multihop else []
    log_terms = error_log_terms(request.error_log) if request.error_log else ""
    queries = list(dict.fromkeys([f"{query} {log_terms}".strip(), *sub_queries]))

    results = [
        search_repository(
            repo_id,
            text,
            top_k=request.top_k,
            mode=request.search_mode,
            language=request.language,
            file_path_prefix=request.file_path_prefix,
            repo_store=repo_store,
            index_store=index_store,
            provider=embedding_provider,
        ).hits
        for text in queries
    ]
    hits = fuse_hit_lists(results, request.top_k)

    expanded = []
    if multihop and hits:
        graph = resolve_repo_relationships(
            repo_id, repo_store, ProcessingStore(index_store.db_path)
        )
        expanded = expand_hits(
            hits,
            graph,
            index_store.load_chunks(repo_id),
            " ".join(queries),
            language=request.language,
            file_path_prefix=request.file_path_prefix,
        )
        hits = hits + expanded
    applied = rewritten or len(queries) > 1 or bool(expanded)

    def respond(
        answer: str,
        gaps: list[str],
        model_name: str,
        citations: list | None = None,
        dropped: int = 0,
        general_context: str = "",
    ) -> AskResponse:
        citations = citations or []
        general_context = general_context if request.allow_general_knowledge else ""
        return AskResponse(
            repo_id=repo_id,
            commit_sha=commit_sha,
            question=request.question,
            answer=answer,
            verified_citations=citations,
            dropped_citations_count=dropped,
            retrieved_evidence=[EvidenceItem.model_validate(h.model_dump()) for h in hits],
            gaps_and_uncertainty=gaps,
            grounding_status=grounding_status(
                len(hits), len(citations), dropped, gaps, general=bool(general_context)
            ),
            model_name=model_name,
            search_mode=request.search_mode,
            retrieval_queries=queries,
            multihop_applied=applied,
            general_context=general_context,
        )

    prompt = build_prompt(request, hits)
    if not prompt.shown:
        gaps = ["Retrieval returned no usable evidence. Try other terms or remove filters."]
        model_name = answer_provider.model_name
        general = ""
        if request.allow_general_knowledge and answer_provider.is_configured:
            # Only general_context is taken from this reply: the answer text is fixed below and
            # any citations are discarded, because there is nothing they could cite.
            try:
                raw = answer_provider.generate_answer(prompt.system, prompt.user, ANSWER_SCHEMA)
            except RepoGuideError as exc:
                logger.warning("General context unavailable: %s", exc.code)
                gaps.append(f"General technical context was unavailable: {exc.message}")
            else:
                general = raw.general_context
        if general:
            return respond(
                GENERAL_KNOWLEDGE_NOTE,
                [GENERAL_KNOWLEDGE_NOTE],
                raw.model_version or model_name,
                general_context=general,
            )
        return respond(
            "No matching code or documentation was found, so this question cannot be answered "
            "from the repository.",
            gaps,
            model_name,
        )

    raw = answer_provider.generate_answer(prompt.system, prompt.user, ANSWER_SCHEMA)
    verified, dropped = verify_citations(
        raw.citations, prompt.shown, repo_id=repo_id, commit_sha=commit_sha
    )
    gaps = list(raw.gaps_and_uncertainty)
    if prompt.omitted:
        gaps.append(f"{prompt.omitted} retrieved chunk(s) did not fit in the prompt.")
    if prompt.truncated:
        gaps.append(f"{prompt.truncated} retrieved chunk(s) were truncated to fit the prompt.")
    general = raw.general_context if request.allow_general_knowledge else ""
    answer = raw.answer or "The retrieved repository evidence does not answer this question."
    if not verified and general:
        # General knowledge only: the model's own answer is unverified, so it is replaced.
        answer = GENERAL_KNOWLEDGE_NOTE
        gaps.append(GENERAL_KNOWLEDGE_NOTE)
    elif not verified:
        gaps.append(UNSUPPORTED_NOTE)
    return respond(
        answer,
        gaps,
        raw.model_version or answer_provider.model_name,
        verified,
        dropped,
        general_context=general,
    )
