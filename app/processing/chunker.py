"""Turn one file into line-exact, non-overlapping chunks.

Invariant: ``chunk.content == "\\n".join(lines[start_line - 1 : end_line])``.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass

from app.processing.models import Chunk, Relationship, Symbol
from app.processing.parser import ParseError, parse_source, supports

logger = logging.getLogger(__name__)

MAX_CHUNK_LINES = 120
MAX_CHUNK_CHARS = 4000

_HEADING = re.compile(r"^ {0,3}#{1,3}(?:[ \t]+(.*))?$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
# Lines holding only closing punctuation carry no information on their own.
_PUNCTUATION_ONLY = re.compile(r"^[\s{}()\[\];,]*$")


@dataclass(frozen=True)
class Span:
    start_line: int
    end_line: int
    symbol_name: str | None
    symbol_type: str


@dataclass(frozen=True)
class FileResult:
    chunks: list[Chunk]
    relationships: list[Relationship]
    used_fallback: bool


def split_lines(content: str) -> list[str]:
    """Lines as ingestion counts them: split on ``\\n`` only; a final newline adds none."""
    if not content:
        return []
    lines = content.split("\n")
    if content.endswith("\n"):
        lines.pop()
    return lines


def _symbol_spans(lines: list[str], symbols: list[Symbol]) -> list[Span]:
    """Give every line to its innermost symbol (or the module), then group runs.

    A class therefore yields its header/attribute segments while each method is its own
    chunk, so no line is stored twice.
    """
    owner: list[Symbol | None] = [None] * len(lines)
    # Parents sort before their children, so children paint over them.
    for symbol in sorted(symbols, key=lambda s: (s.start_line, -s.end_line)):
        first, last = max(symbol.start_line, 1), min(symbol.end_line, len(lines))
        if first > last:
            continue
        current = owner[first - 1]
        if current and (current.start_line, current.end_line) == (first, last):
            continue  # e.g. a one-line class and its method: keep the outer symbol
        owner[first - 1 : last] = [symbol] * (last - first + 1)

    spans: list[Span] = []
    begin = 0
    for index in range(1, len(lines) + 1):
        if index < len(lines) and owner[index] is owner[begin]:
            continue
        symbol = owner[begin]
        if symbol:
            spans.append(Span(begin + 1, index, symbol.name, symbol.type))
        elif any(not _PUNCTUATION_ONLY.match(line) for line in lines[begin:index]):
            spans.append(Span(begin + 1, index, None, "module"))
        begin = index
    # A class's lone closing brace after its last method is not worth a chunk.
    return [
        s for s in spans
        if any(not _PUNCTUATION_ONLY.match(line) for line in lines[s.start_line - 1 : s.end_line])
    ]


def _markdown_spans(lines: list[str]) -> list[Span]:
    """One section per ``#``/``##``/``###`` heading; headings inside code fences are ignored."""
    starts: list[tuple[int, str | None]] = [(1, None)]
    fence = ""
    for number, line in enumerate(lines, start=1):
        marker = _FENCE.match(line)
        if fence:
            if marker and marker.group(1).startswith(fence) and not marker.group(2).strip():
                fence = ""
            continue
        if marker:
            fence = marker.group(1)
            continue
        heading = _HEADING.match(line)
        if heading:
            title = (heading.group(1) or "").strip().rstrip("#").strip()[:200] or None
            if number == 1:
                starts[0] = (1, title)
            else:
                starts.append((number, title))
    ends = [start - 1 for start, _ in starts[1:]] + [len(lines)]
    return [
        Span(start, end, title, "doc_section")
        for (start, title), end in zip(starts, ends, strict=True)
    ]


def _trim(lines: list[str], span: Span) -> Span | None:
    """Drop blank lines at the edges of a span; None if nothing else remains."""
    start, end = span.start_line, span.end_line
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    if start > end:
        return None
    return Span(start, end, span.symbol_name, span.symbol_type)


def _bounded(lines: list[str], span: Span) -> list[Span]:
    """Split an oversized span into contiguous pieces, preferring blank-line boundaries.

    No line is dropped or cut. A single line longer than the character cap stays whole,
    because ranges are line-based.
    """
    pieces: list[Span] = []
    start = span.start_line
    while start <= span.end_line:
        end, size = start, len(lines[start - 1])
        while (
            end < span.end_line
            and end - start + 1 < MAX_CHUNK_LINES
            and size + 1 + len(lines[end]) <= MAX_CHUNK_CHARS
        ):
            size += 1 + len(lines[end])
            end += 1
        if end < span.end_line:
            floor = start + (end - start) * 2 // 3
            for candidate in range(end, floor, -1):
                if not lines[candidate - 1].strip():
                    end = candidate
                    break
        pieces.append(Span(start, end, span.symbol_name, span.symbol_type))
        start = end + 1
    return pieces


def chunk_file(
    repo_id: int, commit_sha: str, path: str, language: str, content: str
) -> FileResult:
    """Chunk one file. A parser failure of any kind falls back to plain line windows."""
    lines = split_lines(content)
    if not any(line.strip() for line in lines):
        return FileResult([], [], False)

    spans: list[Span] | None = None
    relationships: list[Relationship] = []
    if language == "markdown":
        spans = _markdown_spans(lines)
    elif supports(language):
        try:
            parsed = parse_source(path, language, content)
            spans = _symbol_spans(lines, parsed.symbols)
            relationships = parsed.relationships
        except ParseError:
            logger.info("Syntax errors in a %s file; using fallback chunker", language)
        except Exception as exc:  # noqa: BLE001 - one bad file must not fail the repository
            logger.warning("Parser failed (%s); using fallback chunker", exc.__class__.__name__)

    used_fallback = spans is None
    if spans is None:
        spans = [Span(1, len(lines), None, "fallback")]

    chunks: list[Chunk] = []
    for span in spans:
        trimmed = _trim(lines, span)
        if trimmed is None:
            continue
        for piece in _bounded(lines, trimmed):
            text = "\n".join(lines[piece.start_line - 1 : piece.end_line])
            if not text.strip():
                continue
            identity = "\0".join(
                (
                    str(repo_id), commit_sha, path, str(piece.start_line), str(piece.end_line),
                    piece.symbol_type, piece.symbol_name or "",
                )
            )
            chunks.append(
                Chunk(
                    chunk_id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                    repo_id=repo_id,
                    commit_sha=commit_sha,
                    file_path=path,
                    language=language,
                    symbol_name=piece.symbol_name,
                    symbol_type=piece.symbol_type,
                    start_line=piece.start_line,
                    end_line=piece.end_line,
                    content=text,
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
            )
    return FileResult(chunks, relationships, used_fallback)
