"""Plain data types produced by processing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Symbol:
    """A named code unit as an inclusive, 1-based line span."""

    name: str
    type: str  # "class" | "function" | "method"
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Relationship:
    source_path: str
    target: str
    relation_type: str
    line_number: int


@dataclass(frozen=True)
class Chunk:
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
    content_hash: str
