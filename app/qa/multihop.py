"""Deterministic cross-file retrieval: import resolution, query rewriting and 1-hop expansion.

Everything here works on one repository's stored files; nothing is executed or fetched.
"""

from __future__ import annotations

import posixpath
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field

from app.indexing.search import RRF_K, bm25_ranking
from app.indexing.service import SearchHit
from app.ingest.store import RepoStore
from app.processing.languages import detect_language
from app.processing.store import ProcessingStore
from app.qa.models import ConversationTurn
from app.security import redact_secrets

MAX_SUB_QUERIES = 3
MAX_EXPANDED_CHUNKS = 6
MAX_SEED_FILES = 5
MAX_CONTEXT_TERMS = 12

_JS_LANGUAGES = frozenset({"javascript", "jsx", "typescript", "tsx"})
_JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
_MAX_PACKAGE_FILES = 10


# ------------------------------------------------------------------ import resolution


@dataclass
class ImportGraph:
    """Resolved file-to-file edges of one repository."""

    imports: dict[str, set[str]] = field(default_factory=dict)
    imported_by: dict[str, set[str]] = field(default_factory=dict)
    lines: dict[tuple[str, str], int] = field(default_factory=dict)  # first importing line

    def add(self, source: str, target: str, line: int) -> None:
        if source == target:
            return
        self.imports.setdefault(source, set()).add(target)
        self.imported_by.setdefault(target, set()).add(source)
        self.lines[(source, target)] = min(line, self.lines.get((source, target), line))


class _Files:
    def __init__(self, paths: Iterable[str]) -> None:
        self.paths = set(paths)
        self.by_name: dict[str, list[str]] = {}
        for path in sorted(self.paths):
            self.by_name.setdefault(posixpath.basename(path), []).append(path)

    def first(self, candidates: Iterable[str]) -> str | None:
        return next((c for c in candidates if c in self.paths), None)

    def unique_suffix(self, candidates: Iterable[str]) -> str | None:
        """A file ending in ``/candidate``, only if exactly one does. Needs two segments."""
        for candidate in candidates:
            if "/" not in candidate:
                continue
            found = [
                p
                for p in self.by_name.get(posixpath.basename(candidate), [])
                if p == candidate or p.endswith(f"/{candidate}")
            ]
            if len(found) == 1:
                return found[0]
        return None


def _join(*parts: str) -> str | None:
    """A normalized repository-relative path, or None if it escapes the repository."""
    path = posixpath.normpath(posixpath.join(*[p for p in parts if p] or ["."]))
    return None if path == ".." or path.startswith(("../", "/")) else path


def _python_module(files: _Files, source: str, module: str) -> str | None:
    directory = posixpath.dirname(source)
    dots = len(module) - len(module.lstrip("."))
    rest = module[dots:].replace(".", "/")
    if dots:
        if dots - 1 > (directory.count("/") + 1 if directory else 0):
            return None  # climbs above the repository root
        for _ in range(dots - 1):
            directory = posixpath.dirname(directory)
        base = posixpath.join(directory, rest) if rest else directory
        init = posixpath.join(base, "__init__.py")
        return files.first([f"{base}.py", init] if rest else [init])
    candidates = [f"{rest}.py", f"{rest}/__init__.py"]
    sibling = [posixpath.join(directory, c) for c in candidates]
    return files.first(candidates + sibling) or files.unique_suffix(candidates)


def _imported_names(lines: list[str], line_number: int, module: str) -> list[str]:
    """Names in the ``from <module> import a, b`` statement starting on ``line_number``."""
    statement = ""
    for line in lines[line_number - 1 : line_number + 49]:
        code = line.split("#")[0].strip()
        statement += f" {code.rstrip(chr(92))}"
        if not code.endswith("\\") and statement.count("(") <= statement.count(")"):
            break
    match = re.match(r"\s*from\s+([\w.]+)\s+import\s+(.*)", statement)
    if not match or match.group(1) != module:
        return []
    names = match.group(2).strip().strip("()").split(",")
    return [n.split()[0] for n in names if n.split() and n.split()[0].isidentifier()]


def _javascript(files: _Files, source: str, target: str) -> str | None:
    if target.startswith("."):
        base = _join(posixpath.dirname(source), target)
        find = files.first
    elif target.startswith(("@/", "~/")):  # a conventional source-root alias
        base = target[2:]
        find = files.unique_suffix
    else:
        return None  # a package from outside the repository
    if base is None:
        return None
    candidates = [base]
    stem, extension = posixpath.splitext(base)
    if extension in (".js", ".jsx"):  # TypeScript ESM imports name the emitted file
        candidates += [f"{stem}.ts", f"{stem}.tsx"]
    candidates += [f"{base}{e}" for e in _JS_EXTENSIONS]
    candidates += [posixpath.join(base, f"index{e}") for e in _JS_EXTENSIONS]
    return find([c.removeprefix("./") for c in candidates])


def _go_package(files: _Files, target: str) -> list[str]:
    parts = target.split("/")
    # The module prefix is unknown, so try the longest directory suffix first.
    for start in range(len(parts) - 1):
        suffix = "/".join(parts[start:])
        found = [
            p
            for p in files.paths
            if p.endswith(".go")
            and not p.endswith("_test.go")
            and (posixpath.dirname(p) == suffix or posixpath.dirname(p).endswith(f"/{suffix}"))
        ]
        if found and len({posixpath.dirname(p) for p in found}) == 1:
            return sorted(found)[:_MAX_PACKAGE_FILES]
    return []


def _resolve(files: _Files, source: str, target: str, relation: str) -> list[str]:
    language = detect_language(source)
    found: str | None = None
    if language == "python":
        found = _python_module(files, source, target)
    elif language in _JS_LANGUAGES:
        found = _javascript(files, source, target)
    elif language == "java":
        path = f"{target.replace('.', '/')}.java"
        found = files.first([path]) or files.unique_suffix([path])
    elif language in ("c", "cpp"):
        local = _join(posixpath.dirname(source), target)
        found = files.first([c for c in (local, target) if c]) or files.unique_suffix([target])
    elif language == "rust" and relation == "mod":
        directory, name = posixpath.split(source)
        if name not in ("main.rs", "lib.rs", "mod.rs"):
            directory = posixpath.join(directory, name.removesuffix(".rs"))
        found = files.first(
            [posixpath.join(directory, f"{target}.rs"),
             posixpath.join(directory, target, "mod.rs")]
        )
    elif language == "go":
        return _go_package(files, target)
    return [found] if found else []


def resolve_repo_relationships(
    repo_id: int, repo_store: RepoStore, processing_store: ProcessingStore
) -> ImportGraph:
    """Map one repository's raw import targets onto its own files. Unresolved ones are skipped."""
    files = _Files(str(f["path"]) for f in repo_store.list_files(repo_id))
    records, _total = processing_store.list_relationships(repo_id, sys.maxsize, 0)
    graph = ImportGraph()
    contents: dict[str, list[str]] = {}
    for record in records:
        source, target = str(record["source_path"]), str(record["target"])
        line = int(str(record["line_number"]))
        if source not in files.paths:
            continue
        found = _resolve(files, source, target, str(record["relation_type"]))
        if detect_language(source) == "python":
            # "from package import module": the stored target names only the package.
            if source not in contents:
                stored = repo_store.get_file(repo_id, source)
                contents[source] = str(stored["content"]).split("\n") if stored else []
            for name in _imported_names(contents[source], line, target):
                submodule = _python_module(files, source, f"{target}.{name}")
                if submodule:
                    found.append(submodule)
        for path in found:
            graph.add(source, path, line)
    return graph


# ------------------------------------------------------------------ query planning

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_./-]*[A-Za-z0-9_]|[A-Za-z]")
_STOPWORDS = frozenset(
    ["a", "about", "across", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been", "being", "between", "both", "but", "by", "can", "could", "did", "do", "does", "done", "each", "end", "explain", "find", "for", "from", "get", "gets", "give", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "more", "my", "of", "on", "or", "our", "over", "please", "show", "so", "some", "tell", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "to", "trace", "tell", "us", "use", "used", "uses", "using", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "work", "works", "would", "you", "your", "happen", "happens", "flow", "code", "file", "files", "called", "call"]
)
_ANAPHORA = re.compile(r"\b(it|its|that|this|those|these|they|them|there|one|same)\b", re.IGNORECASE)
_OPENERS = re.compile(r"^(and|also|but|so|then|what about|how about)\b", re.IGNORECASE)
_FROM_TO = re.compile(r"\bfrom\s+(?:the\s+)?(.+?)\s+(?:to|into)\s+(?:the\s+)?(.+?)\s*[?.!]*$", re.IGNORECASE)
_ARROW = re.compile(r"\s*(?:->|=>|→)\s*")
_CLAUSES = re.compile(r"\s*(?:;|\band then\b|\bthen\b|\band (?=how|where|what|which|why)\b)\s*", re.IGNORECASE)
_LAYERS = {
    "frontend": "ui component page form client",
    "ui": "component page form client",
    "client": "request fetch api",
    "api": "route router endpoint handler controller",
    "backend": "route service handler controller",
    "database": "db store repository model query sql",
    "db": "database store repository model query sql",
    "storage": "store repository database save",
}


def significant_terms(text: str, limit: int = MAX_CONTEXT_TERMS) -> list[str]:
    """Distinct non-stopword terms, code-like identifiers and paths first."""
    words = [w for w in _WORD.findall(text) if len(w) > 2 and w.lower() not in _STOPWORDS]
    code_like = [w for w in words if re.search(r"[_./]|[a-z][A-Z]", w)]
    return list(dict.fromkeys(code_like + words))[:limit]


def is_follow_up(question: str) -> bool:
    """Short and leaning on earlier context."""
    words = question.split()
    if len(words) > 12:
        return False
    return bool(
        _ANAPHORA.search(question)
        or _OPENERS.search(question.strip())
        or not significant_terms(question)
    )


def enrich_follow_up(question: str, history: list[ConversationTurn]) -> str:
    """Add terms from the latest turns to a follow-up; other questions are unchanged."""
    if not history or not is_follow_up(question):
        return question
    terms: list[str] = []
    # The last thing the user asked sets the topic; the last reply refines it.
    for role in ("user", "assistant"):
        turn = next((t for t in reversed(history) if t.role == role), None)
        if turn:
            terms += significant_terms(redact_secrets(turn.content), MAX_CONTEXT_TERMS // 2)
    if re.search(r"\btest(s|ed|ing)?\b", question, re.IGNORECASE):
        terms.append("test")
    present = {w.lower() for w in _WORD.findall(question)}
    added = [t for t in dict.fromkeys(terms) if t.lower() not in present]
    return " ".join([question, *added])


def decompose(question: str) -> list[str]:
    """Up to three focused sub-queries for a multi-step question; empty otherwise."""
    text = question.strip().rstrip("?.! ")
    stages: list[str] = []
    topic = ""
    match = _FROM_TO.search(text)
    if match:
        stages = [match.group(1), match.group(2)]
        topic = " ".join(significant_terms(text[: match.start()], 4))
    elif len(_ARROW.split(text)) > 1:
        stages = _ARROW.split(text)
    else:
        clauses = [c for c in _CLAUSES.split(text) if significant_terms(c)]
        if len(clauses) > 1:
            return list(dict.fromkeys(" ".join(significant_terms(c)) for c in clauses))[
                :MAX_SUB_QUERIES
            ]
    queries = []
    for stage in stages[: MAX_SUB_QUERIES - bool(topic)]:
        words = significant_terms(stage, 4) or stage.split()
        related = [_LAYERS[w.lower()] for w in stage.split() if w.lower() in _LAYERS]
        queries.append(" ".join(filter(None, [topic, *words, *related])))
    if topic:
        queries.append(topic)
    return list(dict.fromkeys(queries))[:MAX_SUB_QUERIES]


def fuse_hit_lists(lists: list[list[SearchHit]], top_k: int) -> list[SearchHit]:
    """Reciprocal Rank Fusion of several result lists (the first is the main query)."""
    if len(lists) == 1:
        return lists[0][:top_k]
    scores: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    found_by: dict[str, int] = {}
    for results in lists:
        for rank, hit in enumerate(results, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            found_by[hit.chunk_id] = found_by.get(hit.chunk_id, 0) + 1
            hits.setdefault(hit.chunk_id, hit)
    best = sorted(scores, key=lambda c: -scores[c])[:top_k]
    return [
        hits[c].model_copy(
            update={
                "score": scores[c],
                "match_reasons": [
                    *hits[c].match_reasons,
                    f"Found by {found_by[c]} of {len(lists)} retrieval queries",
                ],
            }
        )
        for c in best
    ]


# ------------------------------------------------------------------ expansion


def to_hit(chunk: dict[str, object], reasons: list[str]) -> SearchHit:
    """A stored chunk that was selected by structure rather than by search."""
    values = {k: v for k, v in chunk.items() if k not in ("vector_blob", "content_hash")}
    return SearchHit.model_validate(
        {
            **values,
            "score": 0.0,
            "bm25_rank": None,
            "vector_rank": None,
            "matched_via": "relationship",
            "match_reasons": reasons,
        }
    )


def expand_hits(
    seeds: list[SearchHit],
    graph: ImportGraph,
    chunks: list[dict[str, object]],
    query: str,
    *,
    language: str | None = None,
    file_path_prefix: str | None = None,
    limit: int = MAX_EXPANDED_CHUNKS,
) -> list[SearchHit]:
    """Chunks from files one import away from the seeds, at most one per file."""
    by_file: dict[str, list[int]] = {}
    for index, chunk in enumerate(chunks):
        path = str(chunk["file_path"])
        if (language and chunk["language"] != language) or (
            file_path_prefix and not path.startswith(file_path_prefix)
        ):
            continue
        by_file.setdefault(path, []).append(index)

    seed_files = list(dict.fromkeys(h.file_path for h in seeds))[:MAX_SEED_FILES]
    # Per seed, alternate what it imports with what imports it, so neither crowds out.
    queues: list[list[tuple[str, str]]] = []
    for seed in seed_files:
        outgoing = [
            (target, f"Imported by {seed} (L{graph.lines[(seed, target)]})")
            for target in sorted(graph.imports.get(seed, ()))
        ]
        incoming = [
            (source, f"Imports {seed} (L{graph.lines[(source, seed)]})")
            for source in sorted(graph.imported_by.get(seed, ()))
        ]
        queues += [outgoing, incoming]

    neighbours: dict[str, list[str]] = {}
    for position in range(max((len(q) for q in queues), default=0)):
        for queue in queues:
            if position < len(queue):
                path, reason = queue[position]
                if reason not in neighbours.setdefault(path, []):
                    neighbours[path].append(reason)

    taken = {h.chunk_id for h in seeds}
    represented = {h.file_path for h in seeds}
    ranking = bm25_ranking(chunks, query, [i for p in neighbours for i in by_file.get(p, [])])
    rank = {index: position for position, index in enumerate(ranking)}
    expanded: list[SearchHit] = []
    # Files the search missed entirely come first.
    for path in sorted(neighbours, key=lambda p: p in represented):
        if len(expanded) >= limit:
            break
        options = [i for i in by_file.get(path, []) if chunks[i]["chunk_id"] not in taken]
        if options:
            best = min(options, key=lambda i: (rank.get(i, len(rank)), i))
            expanded.append(to_hit(chunks[best], neighbours[path][:3]))
    return expanded
