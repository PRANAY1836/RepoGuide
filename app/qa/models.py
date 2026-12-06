"""Request, response and LLM-output models for repository Q&A."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.indexing.service import SearchMode
from app.security import redact_secrets, strip_ansi_codes

# "general_knowledge": nothing in the repository was verified, and the reply is general
# technical background (general_context) only. It is never a repository-grounded answer.
GroundingStatus = Literal[
    "grounded", "partially_grounded", "insufficient_evidence", "general_knowledge"
]


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(..., max_length=4000)
    conversation_history: list[ConversationTurn] = Field(default_factory=list, max_length=10)
    error_log: str | None = Field(default=None, max_length=16_000)
    top_k: int = Field(default=8, ge=1, le=20)
    search_mode: SearchMode = "hybrid"
    language: str | None = Field(default=None, max_length=50)
    file_path_prefix: str | None = Field(default=None, max_length=1000)
    enable_multihop: bool = True
    # Lets the model add clearly separated general background (never cited, never repo facts).
    allow_general_knowledge: bool = True

    @field_validator("error_log")
    @classmethod
    def redact_error_log(cls, value: str | None) -> str | None:
        # Redacted on arrival, so no later step can see the original.
        return None if value is None else redact_secrets(strip_ansi_codes(value))

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class RawCitation(BaseModel):
    """One citation as the model claimed it. Strict: "3" or true are not line numbers."""

    model_config = ConfigDict(strict=True)

    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    quote: str


class RawAnswer(BaseModel):
    """Unverified model output. Citations stay untyped so one bad entry drops only itself."""

    answer: str
    citations: list[object] = Field(default_factory=list)
    gaps_and_uncertainty: list[str] = Field(default_factory=list)
    general_context: str = ""  # general knowledge outside the repository; never verified
    model_version: str | None = None  # the model the API says actually answered
    extra: dict[str, object] = Field(default_factory=dict)  # other keys of the JSON reply


class VerifiedCitation(BaseModel):
    chunk_id: str
    file_path: str
    symbol_name: str | None
    start_line: int
    end_line: int
    commit_sha: str
    quote: str


class EvidenceItem(BaseModel):
    chunk_id: str
    file_path: str
    language: str
    symbol_name: str | None
    symbol_type: str
    start_line: int
    end_line: int
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    matched_via: Literal["both", "lexical", "semantic", "relationship"]
    match_reasons: list[str]


class AskResponse(BaseModel):
    repo_id: int
    commit_sha: str
    question: str
    answer: str
    verified_citations: list[VerifiedCitation]
    dropped_citations_count: int
    retrieved_evidence: list[EvidenceItem]
    gaps_and_uncertainty: list[str]
    grounding_status: GroundingStatus
    model_name: str
    search_mode: SearchMode
    retrieval_queries: list[str] = Field(default_factory=list)
    multihop_applied: bool = False
    # General technical background from the model, not from the repository. It carries no
    # citations and never affects grounding_status. Empty unless allow_general_knowledge.
    general_context: str = ""


class DirectorySummary(BaseModel):
    path: str
    file_count: int
    languages: list[str]
    summary: str | None = None  # model-written, not verified


class EntryPoint(BaseModel):
    path: str
    reason: str


class KeyModule(BaseModel):
    path: str
    in_degree: int
    out_degree: int
    summary: str | None = None  # model-written, not verified


class LearnResponse(BaseModel):
    repo_id: int
    commit_sha: str
    project_overview: str
    important_directories: list[DirectorySummary]
    entry_points: list[EntryPoint]
    key_modules: list[KeyModule]
    key_execution_flows: list[str]
    suggested_next_questions: list[str]
    verified_citations: list[VerifiedCitation]
    dropped_citations_count: int
    gaps_and_uncertainty: list[str]
    grounding_status: GroundingStatus
    model_name: str
