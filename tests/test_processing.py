"""Code-aware processing: chunking, line preservation, persistence and API."""

from __future__ import annotations

import hashlib
import itertools
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.ingest.service_types import IngestedFile, RepoMetadata
from app.ingest.store import RepoStore
from app.main import create_app
from app.processing import chunker
from app.processing.chunker import (
    MAX_CHUNK_CHARS,
    MAX_CHUNK_LINES,
    chunk_file,
    split_lines,
)
from app.processing.languages import detect_language
from app.processing.service import process_repository
from app.processing.store import ProcessingStore

KEY = "test-api-key"
SHA = "a" * 40

PYTHON = '''import os
from .util import helper
from . import sibling

TIMEOUT = 5


# Authentication entry point.
class AuthService:
    retries = 3

    @staticmethod
    def login(user):
        return user

    def logout(self):
        def inner():
            return 1
        return inner()


def main():
    return AuthService.login("a")


if __name__ == "__main__":
    main()
'''

JAVASCRIPT = '''import express from "express";
const fs = require("fs");
export * from "./other";

const app = express();

export function start(port) {
  return app.listen(port);
}

export const stop = async () => {
  await import("./shutdown");
};

class Router {
  add(path) {
    return path;
  }
}

app.get("/health", (req, res) => res.send("ok"));
'''

TYPESCRIPT = '''import { Injectable } from "@angular/core";

export interface User {
  id: number;
}

export class UserService {
  private cache: User[] = [];

  find(id: number): User | undefined {
    return this.cache.find((u) => u.id === id);
  }
}
'''

GO = '''package main

import (
\t"fmt"
\t"net/http"
)

type Server struct {
\taddr string
}

// Run starts the server.
func (s *Server) Run() error {
\treturn http.ListenAndServe(s.addr, nil)
}

func main() {
\tfmt.Println("hi")
}
'''

JAVA = '''import java.util.List;

public class Billing {
    private int total;

    public Billing() {
    }

    @Override
    public String toString() {
        return "b";
    }
}
'''

RUST = '''use std::fmt;
mod config;

struct Point;

impl Point {
    #[inline]
    fn norm(&self) -> u32 {
        0
    }
}
'''

C = '''#include <stdio.h>
#include "local.h"

typedef struct {
    int x;
} Vec;

static int *make(void) {
    return 0;
}
'''

CPP = '''#include <string>

namespace app {
class Greeter {
public:
    void hello() {}
};
}

void app::Greeter::bye() {}
'''

MARKDOWN = '''intro text

# Title
body

## Install
```bash
# not a heading
```

### Detail ##
more
'''


def assert_exact(content: str, chunks: list) -> None:
    lines = split_lines(content)
    for chunk in chunks:
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
        assert chunk.content == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        assert chunk.content_hash == hashlib.sha256(chunk.content.encode()).hexdigest()


def chunks_of(path: str, content: str):
    result = chunk_file(1, SHA, path, detect_language(path), content)
    assert_exact(content, result.chunks)
    return result


def names(result) -> set[tuple[str | None, str]]:
    return {(c.symbol_name, c.symbol_type) for c in result.chunks}


def targets(result) -> set[tuple[str, str]]:
    return {(r.target, r.relation_type) for r in result.relationships}


def covered(chunks: list) -> set[int]:
    return {n for c in chunks for n in range(c.start_line, c.end_line + 1)}


def non_blank(source: str) -> set[int]:
    return {n for n, line in enumerate(split_lines(source), 1) if line.strip()}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("a/b.py", "python"), ("a.jsx", "jsx"), ("a.mjs", "javascript"), ("a.ts", "typescript"),
        ("a.tsx", "tsx"), ("A.java", "java"), ("a.go", "go"), ("a.rs", "rust"), ("a.h", "c"),
        ("a.cc", "cpp"), ("README.md", "markdown"), ("a.json", "json"), ("a.yml", "yaml"),
        ("a.toml", "toml"), ("Dockerfile", "dockerfile"), ("Dockerfile.prod", "dockerfile"),
        ("a.sh", "shell"), ("a.sql", "sql"), ("a.htm", "html"), ("a.css", "css"),
        ("LICENSE", "text"), ("a.unknown", "text"),
    ],
)
def test_language_detection(path: str, expected: str) -> None:
    assert detect_language(path) == expected


def test_python_symbols_module_code_and_imports() -> None:
    result = chunks_of("svc.py", PYTHON)
    assert not result.used_fallback
    assert {
        ("AuthService", "class"), ("AuthService.login", "method"),
        ("AuthService.logout", "method"), ("main", "function"), (None, "module"),
    } <= names(result)
    login = next(c for c in result.chunks if c.symbol_name == "AuthService.login")
    assert login.content.startswith("    @staticmethod")
    header = next(c for c in result.chunks if c.symbol_name == "AuthService")
    assert header.content.startswith("# Authentication entry point.")
    assert targets(result) == {("os", "import"), (".util", "import"), (".sibling", "import")}
    assert [r.line_number for r in result.relationships] == [1, 2, 3]
    # Every non-blank line is stored exactly once.
    assert non_blank(PYTHON) <= covered(result.chunks)
    assert sum(c.end_line - c.start_line + 1 for c in result.chunks) == len(covered(result.chunks))


def test_javascript_and_typescript() -> None:
    js = chunks_of("server.js", JAVASCRIPT)
    assert {
        ("start", "function"), ("stop", "function"), ("Router", "class"), ("Router.add", "method")
    } <= names(js)
    assert any('app.get("/health"' in c.content and c.symbol_type == "module" for c in js.chunks)
    assert targets(js) == {
        ("express", "import"), ("fs", "require"), ("./other", "re_export"),
        ("./shutdown", "dynamic_import"),
    }
    ts = chunks_of("user.ts", TYPESCRIPT)
    assert {("User", "class"), ("UserService", "class"), ("UserService.find", "method")} <= names(ts)
    assert targets(ts) == {("@angular/core", "import")}
    tsx = chunks_of("App.tsx", "export function App() {\n  return <div>hi</div>;\n}\n")
    assert ("App", "function") in names(tsx)
    jsx = chunks_of("App.jsx", "const App = () => <div>hi</div>;\n")
    assert ("App", "function") in names(jsx)


@pytest.mark.parametrize(
    ("path", "source", "symbols", "imports"),
    [
        (
            "main.go", GO,
            {("Server", "class"), ("Server.Run", "method"), ("main", "function")},
            {("fmt", "import"), ("net/http", "import")},
        ),
        (
            "Billing.java", JAVA,
            {("Billing", "class"), ("Billing.Billing", "method"), ("Billing.toString", "method")},
            {("java.util.List", "import")},
        ),
        (
            "lib.rs", RUST,
            {("Point", "class"), ("Point.norm", "method")},
            {("std::fmt", "use"), ("config", "mod")},
        ),
        (
            "v.c", C,
            {("Vec", "class"), ("make", "function")},
            {("stdio.h", "include"), ("local.h", "include")},
        ),
        (
            "g.cpp", CPP,
            {("app.Greeter", "class"), ("app.Greeter.hello", "method"),
             ("app.Greeter.bye", "method")},
            {("string", "include")},
        ),
    ],
)
def test_compiled_languages(path: str, source: str, symbols: set, imports: set) -> None:
    result = chunks_of(path, source)
    assert not result.used_fallback
    assert symbols <= names(result)
    assert targets(result) == imports


def test_markdown_sections_follow_headings() -> None:
    result = chunks_of("README.md", MARKDOWN)
    assert [(c.symbol_name, c.start_line, c.end_line) for c in result.chunks] == [
        (None, 1, 1), ("Title", 3, 4), ("Install", 6, 9), ("Detail", 11, 12)
    ]
    assert {c.symbol_type for c in result.chunks} == {"doc_section"}


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("broken.py", "def f(:\n    pass\n\nclass\n"),
        ("broken.ts", "export class {{{\n  nope(\n"),
        ("broken.go", "func (((\n"),
        ("notes.xyz", "one\ntwo\x0cstill two and two\nthree"),
        ("query.sql", "SELECT 1;\n"),
    ],
)
def test_fallback_preserves_lines(path: str, source: str) -> None:
    result = chunks_of(path, source)
    assert result.used_fallback
    assert result.relationships == []
    assert {c.symbol_type for c in result.chunks} == {"fallback"}
    assert non_blank(source) <= covered(result.chunks)


def test_unexpected_parser_crash_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object) -> None:
        raise RecursionError

    monkeypatch.setattr(chunker, "parse_source", boom)
    result = chunks_of("ok.py", "x = 1\n")
    assert result.used_fallback and len(result.chunks) == 1


def test_deeply_nested_source_does_not_fail() -> None:
    chunks_of("deep.js", "x = " + "[" * 5000 + "]" * 5000 + ";\n")
    chunks_of("deep.cpp", "namespace a {\n" * 300 + "}\n" * 300)


def test_bare_ampersand_in_jsx_text_is_not_a_syntax_error() -> None:
    source = """export function A() {
  return <h1>Q & A</h1>;
}
"""
    result = chunks_of("A.tsx", source)
    assert not result.used_fallback
    assert ("A", "function") in names(result)


def test_blank_file_yields_nothing() -> None:
    assert chunk_file(1, SHA, "e.py", "python", "\n\n").chunks == []


@pytest.mark.parametrize("width", [1, 200])  # trips the line cap, then the character cap
def test_oversized_function_is_split_without_loss(width: int) -> None:
    body = "".join(f"    v{i} = '{'x' * width}'\n" for i in range(400))
    source = f"def huge():\n{body}    return 0\n"
    result = chunks_of("big.py", source)
    parts = result.chunks
    assert len(parts) > 1
    assert {(c.symbol_name, c.symbol_type) for c in parts} == {("huge", "function")}
    assert all(c.end_line - c.start_line + 1 <= MAX_CHUNK_LINES for c in parts)
    assert all(len(c.content) <= MAX_CHUNK_CHARS for c in parts)
    assert parts[0].start_line == 1 and parts[-1].end_line == len(split_lines(source))
    assert all(a.end_line + 1 == b.start_line for a, b in itertools.pairwise(parts))
    assert "\n".join(c.content for c in parts) + "\n" == source
    assert len({c.chunk_id for c in parts}) == len(parts)


def test_overlong_single_line_is_kept_whole() -> None:
    source = "x" * (MAX_CHUNK_CHARS * 2) + "\n"
    assert chunks_of("long.txt", source).chunks[0].content == source[:-1]


# ---------------------------------------------------------------- persistence / API


def add_repo(store: RepoStore, name: str, files: dict[str, str], sha: str = SHA) -> int:
    ingested = [
        IngestedFile(
            path=path, language=None, size_bytes=len(text.encode()),
            line_count=len(split_lines(text)),
            sha256=hashlib.sha256(text.encode()).hexdigest(), content=text,
        )
        for path, text in files.items()
    ]
    repo_id, _ = store.save_snapshot(RepoMetadata(full_name=name), sha, None, ingested, [])
    return repo_id


def count(db: Path, table: str, repo_id: int) -> int:
    with closing(sqlite3.connect(db)) as conn:
        query = f"SELECT COUNT(*) FROM {table} WHERE repo_id = ?"
        return conn.execute(query, (repo_id,)).fetchone()[0]


def test_reprocess_is_idempotent_and_repos_are_isolated(tmp_path: Path) -> None:
    db = tmp_path / "repos.db"
    repos = RepoStore(db)
    store = ProcessingStore(db)
    a = add_repo(repos, "o/a", {"svc.py": PYTHON, "README.md": MARKDOWN, "bad.py": "def (:\n"})
    b = add_repo(repos, "o/b", {"main.go": GO}, sha="b" * 40)

    first = process_repository(a, repos, store)
    process_repository(b, repos, store)
    before = store.list_chunks(a, 200, 0)
    relationships = store.list_relationships(a, 200, 0)
    second = process_repository(a, repos, store)

    assert first == second
    assert store.list_chunks(a, 200, 0) == before
    assert store.list_relationships(a, 200, 0) == relationships
    assert count(db, "repo_chunks", a) == first.chunks_created
    assert count(db, "repo_relationships", a) == first.relationships_created == 3
    assert first.files_processed == 3
    assert first.languages == {"python": 2, "markdown": 1}
    assert first.fallback_files == ["bad.py"]
    assert {c["file_path"] for c in before[0]} == {"svc.py", "README.md", "bad.py"}
    assert {c["file_path"] for c in store.list_chunks(b, 200, 0)[0]} == {"main.go"}
    for chunk in before[0]:
        stored = repos.get_file(a, str(chunk["file_path"]))
        assert stored is not None
        lines = split_lines(str(stored["content"]))
        assert chunk["content"] == "\n".join(lines[chunk["start_line"] - 1 : chunk["end_line"]])

    kept = (count(db, "repo_chunks", b), count(db, "repo_relationships", b))
    assert all(kept)
    assert repos.delete_repo(a)
    assert count(db, "repo_chunks", a) == count(db, "repo_relationships", a) == 0
    assert (count(db, "repo_chunks", b), count(db, "repo_relationships", b)) == kept


def test_failed_replace_keeps_previous_results(tmp_path: Path) -> None:
    db = tmp_path / "repos.db"
    repos = RepoStore(db)
    store = ProcessingStore(db)
    repo_id = add_repo(repos, "o/a", {"svc.py": PYTHON})
    process_repository(repo_id, repos, store)
    before = (count(db, "repo_chunks", repo_id), count(db, "repo_relationships", repo_id))
    chunk = chunk_file(repo_id, SHA, "n.py", "python", "x = 1\n").chunks[0]
    with pytest.raises(sqlite3.IntegrityError):
        store.replace(repo_id, [chunk, chunk], [])
    assert (count(db, "repo_chunks", repo_id), count(db, "repo_relationships", repo_id)) == before


def make_client(tmp_path: Path, key: str = "") -> tuple[TestClient, RepoStore]:
    settings = Settings(
        APP_ENV="test", INGEST_API_KEY=key, DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "app.db",
    )
    client = TestClient(create_app(settings_override=settings))
    return client, RepoStore(tmp_path / "repos.db")


def test_api_process_filter_paginate_and_delete(tmp_path: Path) -> None:
    client, repos = make_client(tmp_path)
    repo_id = add_repo(repos, "o/a", {"svc.py": PYTHON, "server.js": JAVASCRIPT})
    base = f"/api/v1/repos/{repo_id}"
    assert client.get(f"{base}/chunks").json()["total"] == 0  # ingest alone does not process

    summary = client.post(f"{base}/process").json()
    assert summary["files_processed"] == 2 and summary["commit_sha"] == SHA

    page = client.get(f"{base}/chunks").json()
    assert page["limit"] == 50 and page["offset"] == 0
    assert page["total"] == summary["chunks_created"]
    one = client.get(f"{base}/chunks?limit=1&offset=1").json()
    assert one["items"] == page["items"][1:2]
    filtered = client.get(
        f"{base}/chunks",
        params={"file_path": "svc.py", "language": "python", "symbol_name": "AuthService.login"},
    ).json()
    assert filtered["total"] == 1
    assert client.get(f"{base}/chunks?language=go").json()["total"] == 0

    rels = client.get(f"{base}/relationships").json()
    assert rels["total"] == summary["relationships_created"]
    only = client.get(f"{base}/relationships?source_path=server.js&limit=2").json()
    assert only["total"] == 4 and len(only["items"]) == 2

    for bad in ("limit=0", "limit=201", "offset=-1", f"offset={2**64}"):
        assert client.get(f"{base}/chunks?{bad}").status_code == 422
        assert client.get(f"{base}/relationships?{bad}").status_code == 422

    assert client.delete(base).status_code == 200
    assert client.get(f"{base}/chunks").status_code == 404


ROUTES = [("POST", "process"), ("GET", "chunks"), ("GET", "relationships")]


@pytest.mark.parametrize(("method", "route"), ROUTES)
def test_api_requires_key_and_known_repo(tmp_path: Path, method: str, route: str) -> None:
    client, repos = make_client(tmp_path, key=KEY)
    repo_id = add_repo(repos, "o/a", {"svc.py": PYTHON})
    url = f"/api/v1/repos/{repo_id}/{route}"
    assert client.request(method, url).status_code == 401
    assert client.request(method, url, headers={"X-API-Key": "wrong"}).status_code == 401
    assert count(tmp_path / "repos.db", "repo_chunks", repo_id) == 0
    assert client.request(method, url, headers={"X-API-Key": KEY}).status_code == 200
    missing = f"/api/v1/repos/999/{route}"
    assert client.request(method, missing, headers={"X-API-Key": KEY}).status_code == 404
