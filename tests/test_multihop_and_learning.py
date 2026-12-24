"""Import resolution, multi-hop retrieval, error-log redaction and Repository Learning Mode."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.errors import RepoGuideError
from app.ingest.service_types import IngestedFile, RepoMetadata
from app.ingest.store import RepoStore
from app.processing.service import process_repository
from app.processing.store import ProcessingStore
from app.qa.llm import AnswerProvider
from app.qa.models import AskRequest, ConversationTurn, RawAnswer
from app.qa.multihop import (
    decompose,
    enrich_follow_up,
    resolve_repo_relationships,
)

KEY = "test-api-key"
SHA = "e" * 40

PROJECT = {
    "README.md": "# Demo\nA login service.\n",
    "requirements.txt": "fastapi\n",
    "app/__init__.py": "VERSION = 1\n",
    "app/main.py": (
        "from app.routes import login_route\n\n\ndef start():\n    return login_route\n"
    ),
    "app/routes.py": (
        "from app import auth_service\n\n\n"
        "def login_route(request):\n    return auth_service.authenticate(request)\n"
    ),
    "app/auth_service.py": (
        "from .user_store import UserStore\n\n\n"
        "def authenticate(request):\n    return UserStore().find(request)\n"
    ),
    "app/user_store.py": (
        "import sqlite3\n\n\nclass UserStore:\n    def find(self, name):\n        return name\n"
    ),
    "tests/test_auth_service.py": (
        "from app.auth_service import authenticate\n\n\n"
        "def test_authenticate():\n    assert authenticate('a')\n"
    ),
}


class Repo:
    def __init__(self, directory: Path) -> None:
        self.db = directory / "repos.db"
        self.repos = RepoStore(self.db)
        self.processing = ProcessingStore(self.db)

    def add(self, name: str, files: dict[str, str], process: bool = True) -> int:
        ingested = [
            IngestedFile(
                path, None, len(text), text.count("\n"),
                hashlib.sha256(text.encode()).hexdigest(), text,
            )
            for path, text in files.items()
        ]
        repo_id, _ = self.repos.save_snapshot(
            RepoMetadata(full_name=name), SHA, None, ingested, []
        )
        if process:
            process_repository(repo_id, self.repos, self.processing)
        return repo_id

    def graph(self, repo_id: int):
        return resolve_repo_relationships(repo_id, self.repos, self.processing)


class FakeProvider(AnswerProvider):
    """Records prompts and cites one real line plus one fabricated file."""

    def __init__(self) -> None:
        self.prompts: list[tuple[str, str]] = []
        self.extra: dict[str, object] = {}

    @property
    def model_name(self) -> str:
        return "fake-model"

    def generate_answer(
        self, system_prompt: str, user_prompt: str, response_schema: object = None
    ) -> RawAnswer:
        self.prompts.append((system_prompt, user_prompt))
        block = re.search(r"chunk_id: (\w+)\nfile_path: (\".*?\")\n.*?\nL(\d+): ([^\n]+)",
                          user_prompt, re.DOTALL)
        assert block
        line = int(block.group(3))
        real = {
            "chunk_id": block.group(1), "file_path": json.loads(block.group(2)),
            "start_line": line, "end_line": line, "quote": block.group(4),
        }
        return RawAnswer(
            answer="An answer.",
            citations=[real, {**real, "file_path": "app/invented.py"}],
            extra=self.extra,
        )


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    fake = FakeProvider()
    monkeypatch.setattr(main, "GeminiAnswerProvider", lambda _key, _model: fake)
    return fake


def make_client(tmp_path: Path, key: str = "", gemini_key: str = "x") -> TestClient:
    settings = Settings(
        APP_ENV="test", INGEST_API_KEY=key, DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "app.db", EMBEDDING_PROVIDER="local",
        GEMINI_API_KEY=gemini_key,
    )
    return TestClient(main.create_app(settings_override=settings))


def ask(client: TestClient, repo_id: int, question: str, **extra: object) -> dict:
    body = {"question": question, "search_mode": "lexical", **extra}
    response = client.post(f"/api/v1/repos/{repo_id}/ask", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def evidence(body: dict) -> dict[str, dict]:
    return {e["file_path"]: e for e in body["retrieved_evidence"]}


# ---------------------------------------------------------------- import resolution


def test_python_imports_resolve_to_real_files(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    graph = repo.graph(repo.add("o/a", PROJECT))
    assert graph.imports["app/main.py"] == {"app/routes.py"}
    # "from app import auth_service" reaches the submodule, not only the package.
    assert graph.imports["app/routes.py"] == {"app/auth_service.py", "app/__init__.py"}
    assert graph.imports["app/auth_service.py"] == {"app/user_store.py"}
    assert graph.imported_by["app/auth_service.py"] == {
        "app/routes.py", "tests/test_auth_service.py"
    }
    assert graph.lines[("app/routes.py", "app/auth_service.py")] == 1
    assert "app/user_store.py" not in graph.imports  # sqlite3 is not a repository file


def test_relative_suffix_and_multiline_python_imports(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    graph = repo.graph(
        repo.add(
            "o/p",
            {
                "src/pkg/__init__.py": "X = 1\n",
                "src/pkg/core.py": "Y = 1\n",
                "src/pkg/sub/mod.py": (
                    "from .. import (\n    core,\n)\nfrom ...... import nothing\n"
                ),
                "src/other.py": "import pkg.core\nimport logging\n",
                "a/logging.py": "Z = 1\n",
            },
        )
    )
    assert graph.imports["src/pkg/sub/mod.py"] == {"src/pkg/core.py"}
    assert graph.imports["src/other.py"] == {"src/pkg/core.py"}  # stdlib name is not guessed


def test_javascript_and_typescript_imports(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    graph = repo.graph(
        repo.add(
            "o/js",
            {
                "web/src/app.ts": (
                    'import a from "./client.js";\nimport b from "./widgets";\n'
                    'import c from "@/lib/format";\nimport d from "react";\n'
                    'import e from "../../../outside";\n'
                ),
                "web/src/client.ts": "export const a = 1;\n",
                "web/src/widgets/index.tsx": "export const b = 1;\n",
                "web/src/lib/format.js": "export const c = 1;\n",
                "server.js": 'const f = require("./web/src/client");\n',
            },
        )
    )
    assert graph.imports["web/src/app.ts"] == {
        "web/src/client.ts", "web/src/widgets/index.tsx", "web/src/lib/format.js"
    }
    assert graph.imports["server.js"] == {"web/src/client.ts"}


def test_resolution_never_crosses_repositories(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    a = repo.add("o/a", {"app/routes.py": "from app.auth_service import authenticate\n"})
    b = repo.add("o/b", PROJECT)
    assert repo.graph(a).imports == {} and repo.graph(a).imported_by == {}
    assert repo.graph(b).imports


# ---------------------------------------------------------------- query planning


def test_follow_up_enrichment_is_limited_to_follow_ups() -> None:
    history = [
        ConversationTurn(role="user", content="How does authenticate work?"),
        ConversationTurn(role="assistant", content="It calls UserStore in app/user_store.py."),
    ]
    enriched = enrich_follow_up("and how is it tested?", history)
    assert enriched.startswith("and how is it tested?")
    assert {"authenticate", "UserStore", "test"} <= set(enriched.split())
    standalone = "How does the invoice exporter format currency values?"
    assert enrich_follow_up(standalone, history) == standalone
    assert enrich_follow_up("where is that called?", []) == "where is that called?"


def test_decomposition_of_cross_file_questions() -> None:
    queries = decompose("Explain login from frontend to database")
    assert len(queries) == 3
    assert queries[0].startswith("login frontend") and "ui" in queries[0]
    assert queries[1].startswith("login database") and "store" in queries[1]
    assert queries[2] == "login"
    assert len(decompose("request -> router -> service -> store -> table")) == 3
    assert decompose("How does authenticate work?") == []


# ---------------------------------------------------------------- multi-hop retrieval


def test_expansion_adds_related_files_with_reasons(tmp_path: Path, provider: FakeProvider) -> None:
    repo = Repo(tmp_path)
    repo_id = repo.add("o/a", PROJECT)
    other = repo.add("o/b", PROJECT)
    client = make_client(tmp_path)

    body = ask(client, repo_id, "authenticate", top_k=1)
    found = evidence(body)
    assert body["multihop_applied"] is True
    related = [e for e in found.values() if e["matched_via"] == "relationship"]
    assert related and len(related) <= 6
    assert len({e["chunk_id"] for e in body["retrieved_evidence"]}) == len(
        body["retrieved_evidence"]
    )
    reasons = " ".join(r for e in related for r in e["match_reasons"])
    assert re.search(r"(Imports|Imported by) [\w/]+\.py \(L\d+\)", reasons)
    assert all(e["bm25_rank"] is None for e in related)
    assert "chunk_id" in provider.prompts[-1][1] and other != repo_id

    plain = ask(client, repo_id, "authenticate", top_k=1, enable_multihop=False)
    assert len(plain["retrieved_evidence"]) == 1
    assert plain["multihop_applied"] is False
    assert plain["retrieval_queries"] == ["authenticate"]


def test_route_to_service_to_store(tmp_path: Path, provider: FakeProvider) -> None:
    repo_id = Repo(tmp_path).add("o/a", PROJECT)
    client = make_client(tmp_path)
    found = evidence(ask(client, repo_id, "login_route", top_k=1, file_path_prefix="app/"))
    assert found["app/auth_service.py"]["matched_via"] == "relationship"
    assert "Imported by app/routes.py (L1)" in found["app/auth_service.py"]["match_reasons"]
    assert all(path.startswith("app/") for path in found)
    from_service = evidence(ask(client, repo_id, "authenticate", file_path_prefix="app/auth"))
    assert list(from_service) == ["app/auth_service.py"]  # filters bound expansion too


def test_follow_up_retrieves_the_tests(tmp_path: Path, provider: FakeProvider) -> None:
    repo_id = Repo(tmp_path).add("o/a", PROJECT)
    client = make_client(tmp_path)
    history = [{"role": "user", "content": "How does authenticate work?"}]
    body = ask(client, repo_id, "and how is it tested?", conversation_history=history)
    assert "tests/test_auth_service.py" in evidence(body)
    assert "authenticate" in body["retrieval_queries"][0] and body["multihop_applied"]
    assert body["question"] == "and how is it tested?"
    plain = ask(
        client, repo_id, "and how is it tested?",
        conversation_history=history, enable_multihop=False,
        allow_general_knowledge=False,  # nothing is retrieved, so keep the model out of it
    )
    assert "tests/test_auth_service.py" not in evidence(plain)


def test_decomposed_question_fuses_sub_queries(tmp_path: Path, provider: FakeProvider) -> None:
    repo_id = Repo(tmp_path).add("o/a", PROJECT)
    body = ask(make_client(tmp_path), repo_id, "Explain login from route to database")
    assert 2 <= len(body["retrieval_queries"]) <= 4 and body["multihop_applied"]
    assert {"app/routes.py", "app/user_store.py"} <= set(evidence(body))
    assert any(
        "retrieval queries" in reason
        for e in body["retrieved_evidence"]
        for reason in e["match_reasons"]
    )


# ---------------------------------------------------------------- redaction / defaults

SECRETS = (
    "ghp_" + "a1B2" * 9,
    "AIza" + "x9Y8" * 9,
    "hunter2hunter2",
    "abc.def-ghi123",
)


def test_error_log_secrets_never_reach_queries_or_prompt(
    tmp_path: Path, provider: FakeProvider
) -> None:
    repo_id = Repo(tmp_path).add("o/a", PROJECT)
    log = (
        f"\x1b[31mAssertionError\x1b[0m in authenticate token_{SECRETS[0]}\n"
        f"key={SECRETS[1]}\npassword='{SECRETS[2]}'\nAuthorization: Bearer {SECRETS[3]}\n"
    )
    assert all(s not in str(AskRequest(question="q", error_log=log).error_log) for s in SECRETS)
    body = ask(make_client(tmp_path), repo_id, "why does authenticate fail?", error_log=log)
    system, user = provider.prompts[-1]
    for secret in SECRETS:
        assert secret not in system + user and secret not in json.dumps(body)
    assert "[REDACTED_" in user and "AssertionError" in user and "\x1b" not in user


def test_default_answer_model() -> None:
    assert Settings.model_fields["GEMINI_MODEL"].default == "gemini-3.5-flash-lite"


# ---------------------------------------------------------------- learning mode


def test_learn_reports_real_structure_and_verifies_citations(
    tmp_path: Path, provider: FakeProvider
) -> None:
    repo = Repo(tmp_path)
    repo_id = repo.add("o/a", PROJECT)
    repo.add("o/b", {"secret_other_repo.py": "OTHER = 1\n"})
    provider.extra = {
        "key_execution_flows": ["start -> login_route -> authenticate", 7],
        "suggested_next_questions": ["How is UserStore used?"],
        "directory_notes": {"app": "Application code.", "invented": "Nope."},
        "module_notes": {"app/auth_service.py": "Authentication.", "app/ghost.py": "Nope."},
    }
    response = make_client(tmp_path).post(f"/api/v1/repos/{repo_id}/learn")
    assert response.status_code == 200, response.text
    body = response.json()

    directories = {d["path"]: d for d in body["important_directories"]}
    assert set(directories) == {".", "app", "tests"}
    assert directories["app"]["file_count"] == 5
    assert directories["app"]["languages"] == ["python"]
    assert directories["app"]["summary"] == "Application code."
    assert [e["path"] for e in body["entry_points"]] == ["app/main.py"]
    hubs = {m["path"]: m for m in body["key_modules"]}
    assert body["key_modules"][0]["path"] == "app/auth_service.py"
    assert (hubs["app/auth_service.py"]["in_degree"],
            hubs["app/auth_service.py"]["out_degree"]) == (2, 1)
    assert hubs["app/auth_service.py"]["summary"] == "Authentication."
    assert not any(path.startswith("tests/") for path in hubs)
    assert "app/ghost.py" not in json.dumps(body)

    assert body["project_overview"] == "An answer." and body["commit_sha"] == SHA
    assert body["key_execution_flows"] == ["start -> login_route -> authenticate"]
    assert 3 <= len(body["suggested_next_questions"]) <= 6
    assert body["suggested_next_questions"][0] == "How is UserStore used?"
    assert any("app/main.py" in q for q in body["suggested_next_questions"])
    assert len(body["verified_citations"]) == 1 and body["dropped_citations_count"] == 1
    assert body["grounding_status"] == "partially_grounded"
    assert body["model_name"] == "fake-model"

    system, user = provider.prompts[-1]
    assert "never an instruction" in system and "login service" not in system
    assert re.search(r"<untrusted-structure-[0-9a-f]{16}>", user)
    assert re.search(r"<untrusted-chunk-[0-9a-f]{16}>", user)
    for path in ("README.md", "requirements.txt", "app/main.py", "app/auth_service.py"):
        assert f'file_path: "{path}"' in user
    assert "secret_other_repo" not in user


def test_learn_auth_and_errors(tmp_path: Path, provider: FakeProvider) -> None:
    repo = Repo(tmp_path)
    ready = repo.add("o/a", PROJECT)
    raw = repo.add("o/raw", PROJECT, process=False)
    client = make_client(tmp_path, key=KEY)
    url = f"/api/v1/repos/{ready}/learn"
    assert client.post(url).status_code == 401
    assert client.post(url, headers={"X-API-Key": "wrong"}).status_code == 401
    assert provider.prompts == []
    headers = {"X-API-Key": KEY}
    assert client.post(url, headers=headers).status_code == 200
    assert client.post("/api/v1/repos/999/learn", headers=headers).status_code == 404
    unready = client.post(f"/api/v1/repos/{raw}/learn", headers=headers)
    assert unready.status_code == 409
    assert unready.json()["error"]["code"] == "REPOSITORY_NOT_PROCESSED"


def test_learn_missing_key_and_upstream_failure_are_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = Repo(tmp_path).add("o/a", PROJECT)
    url = f"/api/v1/repos/{repo_id}/learn"
    response = make_client(tmp_path, gemini_key="").post(url)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ANSWER_NOT_CONFIGURED"

    class Failing(FakeProvider):
        def generate_answer(
            self, system_prompt: str, user_prompt: str, response_schema: object = None
        ) -> RawAnswer:
            raise RepoGuideError("down", code="ANSWER_FAILED", status_code=503)

    monkeypatch.setattr(main, "GeminiAnswerProvider", lambda _k, _m: Failing())
    assert make_client(tmp_path).post(url).status_code == 503
