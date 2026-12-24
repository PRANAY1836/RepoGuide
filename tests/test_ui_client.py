"""RepoGuideClient against the real FastAPI app, plus checks on the Streamlit UI. Offline."""

from __future__ import annotations

import ast
import io
import json
import re
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import main, ui_client
from app.config import Settings
from app.qa.llm import AnswerProvider
from app.qa.models import RawAnswer
from app.ui_client import RepoGuideClient, RepoGuideClientError, locked_api_url

KEY = "ui-test-key-5f3a9c"
APP_FILE = Path(__file__).resolve().parents[1] / "streamlit_app.py"
QUESTION = "Where is authenticate defined?"
SUGGESTED = "How does authenticate work?"
HOSTILE = "![x](https://evil.example/leak) <img src=x>"


class FakeProvider(AnswerProvider):
    """Cites the first real line it was shown; records prompts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    @property
    def model_name(self) -> str:
        return "fake-model"

    def generate_answer(
        self, system_prompt: str, user_prompt: str, response_schema: object = None
    ) -> RawAnswer:
        self.prompts.append(user_prompt)
        block = re.search(
            r"chunk_id: (\w+)\nfile_path: (\".*?\")\n.*?\nL(\d+): ([^\n]+)", user_prompt, re.DOTALL
        )
        assert block
        line = int(block.group(3))
        citation = {
            "chunk_id": block.group(1),
            "file_path": json.loads(block.group(2)),
            "start_line": line,
            "end_line": line,
            "quote": block.group(4),
        }
        return RawAnswer(
            answer=f"It is in auth.py. {HOSTILE}",
            citations=[citation],
            extra={"suggested_next_questions": [SUGGESTED]},
        )


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    fake = FakeProvider()
    monkeypatch.setattr(main, "GeminiAnswerProvider", lambda _key, _model: fake)
    return fake


def server(tmp_path: Path, embedding: str = "local", key: str = KEY) -> TestClient:
    settings = Settings(
        APP_ENV="test", INGEST_API_KEY=key, DATA_DIR=tmp_path,
        SQLITE_DB_PATH=tmp_path / "app.db", EMBEDDING_PROVIDER=embedding,  # type: ignore[arg-type]
        GEMINI_API_KEY="",
    )
    return TestClient(main.create_app(settings_override=settings))


def make_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("demo/auth.py", "def authenticate(user):\n    return user\n")
        archive.writestr("demo/main.py", "from auth import authenticate\n")
        archive.writestr("demo/README.md", "# Demo\nauthenticate users\n")
    return buffer.getvalue()


# ---------------------------------------------------------------- client


def test_api_key_header_is_sent_only_when_configured() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("X-API-Key"))
        return httpx.Response(200, json={"items": []})

    transport = httpx.MockTransport(handler)
    RepoGuideClient("http://api.test", KEY, transport=transport).list_repos()
    RepoGuideClient("http://api.test", "  ", transport=transport).list_repos()
    assert seen == [KEY, None]


@pytest.mark.parametrize("key", [None, "wrong-secret-key"])
def test_bad_key_is_a_401_without_leaking_it(tmp_path: Path, key: str | None) -> None:
    client = RepoGuideClient(api_key=key, client=server(tmp_path))
    for call in (client.list_repos, lambda: client.upload_zip("a.zip", make_zip())):
        with pytest.raises(RepoGuideClientError) as caught:
            call()
        assert (caught.value.status_code, caught.value.code) == (401, "UNAUTHORIZED")
        assert "wrong-secret-key" not in f"{caught.value} {caught.value!r} {client!r}"


@pytest.mark.parametrize(
    "payload",
    [{"detail": f"Forbidden for {KEY}"}, {"error": {"code": KEY, "message": f"bad {KEY}"}}],
)
def test_an_echoed_key_is_scrubbed_from_a_403(payload: dict) -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(403, json=payload))
    with pytest.raises(RepoGuideClientError) as caught:
        RepoGuideClient("http://api.test", KEY, transport=transport).list_repos()
    assert caught.value.status_code == 403
    assert KEY not in f"{caught.value} {caught.value.code} {caught.value.message}"


@pytest.mark.parametrize(
    ("url", "key", "code"),
    [
        ("http://api.test", KEY, "CONNECTION_ERROR"),
        ("not a url", KEY, "INVALID_BACKEND_URL"),
        ("http://api.test", f"{KEY}\nx", "INVALID_API_KEY"),
        ("http://api.test", f"{KEY}é", "INVALID_API_KEY"),
    ],
)
def test_failures_without_a_response_are_clean(url: str, key: str, code: str) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed with {KEY}", request=request)

    client = RepoGuideClient(url, key, transport=httpx.MockTransport(refuse))
    with pytest.raises(RepoGuideClientError) as caught:
        client.health()
    assert (caught.value.status_code, caught.value.code) == (0, code)
    assert KEY not in str(caught.value)
    assert caught.value.__cause__ is None


def test_non_json_response_and_validation_errors(tmp_path: Path) -> None:
    html = httpx.MockTransport(lambda _request: httpx.Response(200, text="<html>"))
    with pytest.raises(RepoGuideClientError, match="HTTP_200"):
        RepoGuideClient("http://api.test", transport=html).health()
    with pytest.raises(RepoGuideClientError) as caught:
        RepoGuideClient(api_key=KEY, client=server(tmp_path)).search_repo(1, "x", top_k=999)
    assert caught.value.code == "VALIDATION_ERROR"
    assert "top_k" in caught.value.message


def test_end_to_end_flow(tmp_path: Path, provider: FakeProvider) -> None:
    client = RepoGuideClient(api_key=KEY, client=server(tmp_path))
    assert client.health()["status"] == "ok"

    repo_id = client.upload_zip("demo.zip", make_zip(), "demo")["repo_id"]
    assert [r["repo_id"] for r in client.list_repos()] == [repo_id]
    assert client.process_repo(repo_id)["chunks_created"] > 0
    hits = client.search_repo(repo_id, "authenticate", mode="lexical")["hits"]
    assert "auth.py" in {h["file_path"] for h in hits}
    assert client.index_repo(repo_id)["total_chunks"] > 0

    long_history = [{"role": "user", "content": "a" * 9000}] * 14  # trimmed by the client
    answer = client.ask_repo(
        repo_id, QUESTION, search_mode="lexical", conversation_history=long_history
    )
    assert answer["model_name"] == "fake-model" and answer["verified_citations"]
    assert client.learn_repo(repo_id)["suggested_next_questions"][0] == SUGGESTED
    assert client.diagnose_ci("E ModuleNotFoundError: No module named 'x'", use_gemini=False)[
        "summary"
    ]
    assert len(provider.prompts) == 2

    assert client.delete_repo(repo_id)["status"] == "deleted"
    assert client.list_repos() == []
    with pytest.raises(RepoGuideClientError) as caught:
        client.delete_repo(repo_id)
    assert caught.value.status_code == 404


def test_index_without_an_embedding_key_is_503(tmp_path: Path) -> None:
    client = RepoGuideClient(api_key=KEY, client=server(tmp_path, embedding="gemini"))
    repo_id = client.upload_zip("demo.zip", make_zip())["repo_id"]
    client.process_repo(repo_id)
    with pytest.raises(RepoGuideClientError) as caught:
        client.index_repo(repo_id)
    assert (caught.value.status_code, caught.value.code) == (503, "EMBEDDING_NOT_CONFIGURED")


# ---------------------------------------------------------------- Streamlit UI


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, None),
        ({"REPOGUIDE_API_URL": "http://api:8000"}, None),
        ({"APP_ENV": "development", "REPOGUIDE_LOCK_API_URL": "false"}, None),
        ({"APP_ENV": "production", "REPOGUIDE_API_URL": "http://api:8000"}, "http://api:8000"),
        ({"REPOGUIDE_LOCK_API_URL": "TRUE", "REPOGUIDE_API_URL": "http://api"}, "http://api"),
        ({"APP_ENV": "production"}, ui_client.DEFAULT_BASE_URL),
    ],
)
def test_locked_api_url(environ: dict[str, str], expected: str | None) -> None:
    assert locked_api_url(environ) == expected


def test_locked_ui_has_no_url_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("REPOGUIDE_LOCK_API_URL", "true")
    monkeypatch.setenv("REPOGUIDE_API_URL", "http://locked.test:8000")
    api = server(tmp_path)
    monkeypatch.setattr(
        ui_client, "RepoGuideClient", lambda url, key: RepoGuideClient(url, key, client=api)
    )
    ui = AppTest.from_file(str(APP_FILE), default_timeout=30).run()
    assert not ui.exception
    assert "Backend URL" not in [t.label for t in ui.sidebar.text_input]
    assert "http://locked.test:8000" in [c.value for c in ui.sidebar.code]


def test_ui_source_is_safe() -> None:
    source = APP_FILE.read_text(encoding="utf-8-sig")
    compile(source, str(APP_FILE), "exec")
    assert "unsafe_allow_html" not in source
    assert "st.html" not in source and "components" not in source
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    assert not [name for name in imported if "sqlite3" in name or "storage" in name]
    assert {name for name in imported if name.split(".")[0] == "app"} <= {
        "app.ui_client",
        *(f"app.ui_client.{n}" for n in dir(ui_client)),
    }


def run_ui(monkeypatch: pytest.MonkeyPatch, api: TestClient) -> AppTest:
    monkeypatch.setattr(
        ui_client,
        "RepoGuideClient",
        lambda url, key: RepoGuideClient(url, key, client=api),
    )
    ui = AppTest.from_file(str(APP_FILE), default_timeout=30).run()
    ui.sidebar.text_input[1].input(KEY).run()
    assert not ui.exception
    return ui


def button(ui: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(b for b in ui.button if b.label.replace("\\", "") == label)


def test_ui_has_no_key_box_when_the_backend_needs_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = server(tmp_path, key="")
    monkeypatch.setattr(
        ui_client, "RepoGuideClient", lambda url, key: RepoGuideClient(url, key, client=api)
    )
    ui = AppTest.from_file(str(APP_FILE), default_timeout=30).run()
    assert not ui.exception and not ui.error
    assert "API Key" not in [t.label for t in ui.sidebar.text_input]


def test_ui_chat_learning_and_suggested_question(
    tmp_path: Path, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = server(tmp_path)
    client = RepoGuideClient(api_key=KEY, client=api)
    repo_id = client.upload_zip("demo.zip", make_zip(), "demo")["repo_id"]
    client.process_repo(repo_id)

    ui = run_ui(monkeypatch, api)
    ui.selectbox(key="search_mode").select("lexical").run()
    ui.chat_input[0].set_value(QUESTION).run()
    assert not ui.exception and not ui.error
    shown = " ".join(m.value for m in ui.markdown)
    assert "It is in auth.py." in shown
    assert "![" not in shown and "](" not in shown
    assert {"Verified Citations (1)"} <= {e.label for e in ui.expander}

    button(ui, "Generate Learning Path").click().run()
    button(ui, SUGGESTED).click().run()
    assert not ui.exception and not ui.error
    assert [t.value for t in ui.text].count(SUGGESTED) == 1
    assert len(provider.prompts) == 3  # two questions and one learning path


def test_ui_index_notice_when_embeddings_are_unconfigured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = server(tmp_path, embedding="gemini")
    client = RepoGuideClient(api_key=KEY, client=api)
    repo_id = client.upload_zip("demo.zip", make_zip(), "demo")["repo_id"]

    ui = run_ui(monkeypatch, api)
    button(ui, "Process").click().run()
    button(ui, "Index").click().run()
    assert not ui.exception and not ui.error
    assert any("lexical search works" in w.value for w in ui.sidebar.warning)
    assert client.search_repo(repo_id, "authenticate", mode="lexical")["hits"]
