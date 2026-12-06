"""RepoGuide web UI. All data comes from the FastAPI backend through ``RepoGuideClient``.

Repository text and model output are untrusted: they are shown with ``st.text`` / ``st.code``
(literal) or escaped first, and raw HTML is never enabled.
"""

from __future__ import annotations

import os
import re
from typing import Any

import streamlit as st

from app.ui_client import (
    DEFAULT_BASE_URL,
    RepoGuideClient,
    RepoGuideClientError,
    locked_api_url,
)

TAB_CHAT = "Repository Chat & Evidence Explorer"
TAB_LEARN = "Learning Mode"
TAB_CI = "CI / Build Failure Diagnosis"
MAX_ERROR_LOG_CHARS = 16_000
SEARCH_MODES = ["hybrid", "lexical", "semantic"]
GROUNDING = {
    "grounded": ("Grounded", "green"),
    "partially_grounded": ("Partially grounded", "orange"),
    "insufficient_evidence": ("Insufficient evidence", "red"),
    "general_knowledge": ("General knowledge (outside repo)", "blue"),
}

_PUNCTUATION = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")
_FENCE = re.compile(r"^[ \t]*```[^\n`]*\n(.*?)(?:^[ \t]*```[ \t]*$|\Z)", re.MULTILINE | re.DOTALL)


# ---------------------------------------------------------------- safe rendering


def esc(value: object) -> str:
    """Make a string literal wherever Streamlit would read it as Markdown."""
    return _PUNCTUATION.sub(r"\\\1", str(value))


def render_prose(text: str) -> None:
    """Model prose as Markdown, with images and inline links disarmed.

    An image URL written by a prompt-injected model would be fetched by the browser and
    could carry repository content away, so ``![`` and ``](`` are broken apart.
    """
    for index, part in enumerate(_FENCE.split(text)):
        if not part.strip():
            continue
        if index % 2:
            st.code(part.rstrip("\n"), language=None)
        else:
            st.markdown(part.replace("![", "! [").replace("](", "] ("))


def render_list(title: str, items: list[str]) -> None:
    if items:
        st.markdown(f"**{title}**")
        for item in items:
            st.markdown(f"- {esc(item)}")


def grounding_badge(result: dict[str, Any]) -> None:
    label, color = GROUNDING.get(result["grounding_status"], ("Unknown grounding", "gray"))
    st.badge(label, color=color)
    dropped = result.get("dropped_citations_count", 0)
    note = f" · {dropped} unverifiable citation(s) dropped" if dropped > 0 else ""
    st.caption(f"Model: {esc(result['model_name'])}{note}")


def render_citations(citations: list[dict[str, Any]]) -> None:
    with st.expander(f"Verified Citations ({len(citations)})"):
        if not citations:
            st.caption("No citation could be verified.")
        for item in citations:
            st.code(
                f"{item['file_path']}:{item['start_line']}-{item['end_line']}", language=None
            )
            symbol = item.get("symbol_name") or "(no symbol)"
            st.text(f"symbol: {symbol} · commit: {item['commit_sha'][:8]}")
            st.code(item["quote"], language=None, wrap_lines=True)


def render_gaps(gaps: list[str]) -> None:
    if gaps:
        st.warning("**Gaps & Uncertainty**\n\n" + "\n".join(f"- {esc(g)}" for g in gaps))


def render_answer(result: dict[str, Any]) -> None:
    grounding_badge(result)
    render_prose(result["answer"])
    general = (result.get("general_context") or "").strip()
    if general:
        st.info("**General Technical Context (Outside Repository)**\n\n" + esc(general))
    render_citations(result["verified_citations"])
    evidence = result["retrieved_evidence"]
    with st.expander(f"Evidence Explorer ({len(evidence)})"):
        if result.get("multihop_applied") and result.get("retrieval_queries"):
            st.markdown("**Retrieval queries (multi-hop)**")
            st.code("\n".join(result["retrieval_queries"]), language=None, wrap_lines=True)
        if not evidence:
            st.caption("Nothing was retrieved.")
        for item in evidence:
            st.code(
                f"{item['file_path']}:{item['start_line']}-{item['end_line']}", language=None
            )
            st.text(
                f"matched_via: {item['matched_via']} · bm25_rank: {item['bm25_rank']} · "
                f"vector_rank: {item['vector_rank']}\n"
                f"match_reasons: {', '.join(item['match_reasons']) or '-'}"
            )
    render_gaps(result["gaps_and_uncertainty"])


def show_error(error: RepoGuideClientError) -> None:
    hint = {
        401: "Check the API key in the sidebar.",
        403: "Check the API key in the sidebar.",
    }.get(error.status_code, "")
    hint = {
        "EMBEDDING_NOT_CONFIGURED": "Choose the lexical search mode; it needs no embeddings.",
        "REPOSITORY_NOT_INDEXED": "Run Index, or choose the lexical search mode.",
        "REPOSITORY_NOT_PROCESSED": "Run Process on this repository first.",
        "ANSWER_NOT_CONFIGURED": "Set GEMINI_API_KEY for the backend and restart it.",
        "REPO_RATE_LIMITED": "Wait a few minutes and try again.",
        "CONNECTION_ERROR": "Is the backend running at the URL in the sidebar?",
    }.get(error.code, hint)
    st.error(f"{esc(error.code)}: {esc(error.message)} {hint}")


# ---------------------------------------------------------------- repository actions


def notify(level: str, message: str) -> None:
    """Queue a message that survives the next rerun. ``message`` must already be safe."""
    st.session_state.setdefault("notices", []).append((level, message))


def failure(step: str, error: RepoGuideClientError) -> None:
    notify("error", f"{step} failed: {esc(error.code)}: {esc(error.message)}")


def run_process(client: RepoGuideClient, repo_id: int) -> bool:
    try:
        with st.spinner("Processing..."):
            summary = client.process_repo(repo_id)
    except RepoGuideClientError as error:
        failure("Process", error)
        return False
    notify(
        "success",
        f"Processed {summary['files_processed']} files into {summary['chunks_created']} chunks.",
    )
    return True


def run_index(client: RepoGuideClient, repo_id: int) -> None:
    try:
        with st.spinner("Indexing..."):
            summary = client.index_repo(repo_id)
    except RepoGuideClientError as error:
        if error.status_code in (502, 503):
            notify(
                "warning",
                "Semantic indexing is unavailable (is GEMINI_API_KEY set on the backend?). "
                "Processing still succeeded and lexical search works. "
                f"Details: {esc(error.code)}: {esc(error.message)}",
            )
        else:
            failure("Index", error)
        return
    notify("success", f"Indexed {summary['total_chunks']} chunks.")


def connect_repository(client: RepoGuideClient) -> None:
    st.subheader("Connect Repository")
    source = st.radio("Source", ["Public GitHub URL", "Upload ZIP"], key="source")
    if source == "Public GitHub URL":
        url = st.text_input("Repository", placeholder="https://github.com/owner/repo")
        ref = st.text_input("Ref (optional)", placeholder="branch, tag or commit SHA")
        archive, name = None, ""
        ready = bool(url.strip())
    else:
        archive = st.file_uploader("ZIP archive", type=["zip"])
        name = st.text_input("Repository name (optional)", max_chars=200)
        url, ref = "", ""
        ready = archive is not None
    pipeline = st.checkbox("Also run Process and Index", value=True)
    if not st.button("Ingest", type="primary", disabled=not ready):
        return
    try:
        with st.spinner("Ingesting..."):
            if archive is None:
                summary = client.ingest_github(url, ref)
            else:
                summary = client.upload_zip(archive.name, archive.getvalue(), name)
    except RepoGuideClientError as error:
        show_error(error)
        return
    repo_id = summary["repo_id"]
    notify("success", f"Ingested {esc(summary['repository'])} ({summary['file_count']} files).")
    for warning in summary.get("warnings", []):
        notify("warning", esc(warning))
    if pipeline and run_process(client, repo_id):
        run_index(client, repo_id)
    st.session_state["repo_id"] = repo_id  # the selector below has not been drawn yet
    st.rerun()


def saved_repositories(client: RepoGuideClient) -> dict[str, Any] | None:
    st.subheader("Saved Repositories")
    try:
        repos = {r["repo_id"]: r for r in client.list_repos()}
    except RepoGuideClientError as error:
        show_error(error)
        return None
    if not repos:
        st.caption("No repositories yet.")
        return None
    if st.session_state.get("repo_id") not in repos:
        st.session_state.pop("repo_id", None)

    def label(repo_id: int) -> str:
        repo = repos[repo_id]
        name = repo.get("full_name") or repo.get("slug")
        return f"{name} @ {repo['commit_sha'][:8]} · {repo['file_count']} files"

    repo_id = st.selectbox("Repository", list(repos), format_func=label, key="repo_id")
    left, middle, right = st.columns(3)
    if left.button("Process"):
        run_process(client, repo_id)
        st.rerun()
    if middle.button("Index"):
        run_index(client, repo_id)
        st.rerun()
    confirmed = st.checkbox("Confirm deletion", key=f"confirm_delete_{repo_id}")
    if right.button("Delete", disabled=not confirmed):
        try:
            client.delete_repo(repo_id)
            notify("success", "Repository deleted.")
        except RepoGuideClientError as error:
            failure("Delete", error)
        st.rerun()
    repo = repos[repo_id]
    return {**repo, "name": repo.get("full_name") or repo.get("slug")}


def sidebar() -> tuple[RepoGuideClient, dict[str, Any] | None]:
    with st.sidebar:
        url = locked_api_url(os.environ)
        if url is None:
            url = st.text_input(
                "Backend URL", value=os.environ.get("REPOGUIDE_API_URL") or DEFAULT_BASE_URL
            )
        else:
            st.caption("Backend URL (locked by the server)")
            st.code(url, language=None)
        client = RepoGuideClient(url, "")
        try:
            health = client.health()
            # Shown only when the backend asks for a key, so local use has no such box.
            if client.auth_required():
                client = RepoGuideClient(url, st.text_input("API Key", type="password"))
            st.badge(f"Backend online · v{esc(health.get('version', '?'))}", color="green")
        except RepoGuideClientError as error:
            st.badge("Backend unreachable", color="red")
            show_error(error)
            return client, None
        for level, message in st.session_state.pop("notices", []):
            getattr(st, level)(message)
        connect_repository(client)
        return client, saved_repositories(client)


# ---------------------------------------------------------------- tabs


def queue_question(question: str) -> None:
    """Button callback: runs before the tabs are drawn, so it may switch them."""
    st.session_state["pending_question"] = question
    st.session_state["main_tabs"] = TAB_CHAT


def chat_tab(client: RepoGuideClient, repo: dict[str, Any], scope: str) -> None:
    history = st.session_state.setdefault("chats", {}).setdefault(scope, [])
    first, second, third = st.columns(3)
    mode = first.selectbox("Search mode", SEARCH_MODES, key="search_mode")
    top_k = second.slider("top_k", 1, 20, 8, key="top_k")
    multihop = third.toggle("Multi-hop retrieval", value=True, key="enable_multihop")
    with st.expander("Attach CI / Test Error Log"):
        error_log = st.text_area(
            "Sent with each question while filled in", key=f"error_log_{scope}", height=150
        )
        if len(error_log) > MAX_ERROR_LOG_CHARS:
            st.caption(f"Only the last {MAX_ERROR_LOG_CHARS} characters are sent.")
    if history and st.button("Clear chat"):
        history.clear()

    transcript = st.container()  # above the input, so a new answer appears in order
    typed = st.chat_input("Ask about this repository", max_chars=4000)
    with transcript:
        for turn in history:
            with st.chat_message("user"):
                st.text(turn["question"])
            with st.chat_message("assistant"):
                render_answer(turn["result"])

        question = (typed or st.session_state.pop("pending_question", "") or "").strip()
        if not question:
            return
        with st.chat_message("user"):
            st.text(question)
        previous = [
            message
            for turn in history
            for message in (
                {"role": "user", "content": turn["question"]},
                {"role": "assistant", "content": turn["result"]["answer"]},
            )
        ]
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the repository..."):
                    result = client.ask_repo(
                        repo["repo_id"],
                        question,
                        conversation_history=previous,
                        error_log=error_log.strip()[-MAX_ERROR_LOG_CHARS:],
                        top_k=top_k,
                        search_mode=mode,
                        enable_multihop=multihop,
                    )
            except RepoGuideClientError as error:
                show_error(error)
                return
            render_answer(result)
        history.append({"question": question, "result": result})


def learning_tab(client: RepoGuideClient, repo: dict[str, Any], scope: str) -> None:
    paths = st.session_state.setdefault("learning", {})
    if st.button("Generate Learning Path", type="primary"):
        try:
            with st.spinner("Studying the repository..."):
                paths[scope] = client.learn_repo(repo["repo_id"])
        except RepoGuideClientError as error:
            show_error(error)
    result = paths.get(scope)
    if not result:
        return

    st.subheader("Project Overview")
    grounding_badge(result)
    render_prose(result["project_overview"])

    st.subheader("Important Directories")
    for item in result["important_directories"]:
        st.code(item["path"], language=None)
        st.text(f"{item['file_count']} files · {', '.join(item['languages'])}")
        if item.get("summary"):
            st.text(f"Model note (unverified): {item['summary']}")
    st.subheader("Entry Points")
    for item in result["entry_points"]:
        st.code(item["path"], language=None)
        st.text(item["reason"])
    st.subheader("Core / Hub Modules")
    for item in result["key_modules"]:
        st.code(item["path"], language=None)
        st.text(f"imported by {item['in_degree']} · imports {item['out_degree']}")
        if item.get("summary"):
            st.text(f"Model note (unverified): {item['summary']}")
    st.subheader("Key Execution Flows")
    for flow in result["key_execution_flows"]:
        st.markdown(f"- {esc(flow)}")

    render_citations(result["verified_citations"])
    render_gaps(result["gaps_and_uncertainty"])

    st.subheader("Suggested Next Questions")
    for number, question in enumerate(result["suggested_next_questions"]):
        st.button(
            esc(question), key=f"next_{scope}_{number}", on_click=queue_question, args=(question,)
        )


def diagnosis_tab(client: RepoGuideClient) -> None:
    st.caption("A standalone check of a build log. It does not use the selected repository.")
    with st.form("diagnose"):
        log_text = st.text_area("CI build log or stack trace", height=220)
        question = st.text_input(
            "Question",
            value="Why did this build fail, what changed, and what should I fix next?",
            max_chars=1000,
        )
        use_gemini = st.checkbox("Use Gemini when the backend has a key", value=True)
        submitted = st.form_submit_button("Diagnose")
    if submitted:
        st.session_state.pop("diagnosis", None)
        if not log_text.strip():
            st.error("Paste a log first.")
            return
        try:
            with st.spinner("Diagnosing..."):
                st.session_state["diagnosis"] = client.diagnose_ci(
                    log_text, question=question.strip(), use_gemini=use_gemini
                )
        except RepoGuideClientError as error:
            show_error(error)
    result = st.session_state.get("diagnosis")
    if not result:
        return

    st.text(
        f"Category: {result['failure_category']} · Confidence: {result['confidence_level']} · "
        f"Mode: {result['diagnosis_mode']}"
    )
    if result.get("prompt_injection_detected"):
        st.warning("The log contains text that looks like a prompt injection.")
    st.subheader("Summary")
    st.text(result["summary"])
    st.subheader("Root cause")
    st.text(result["root_cause"])
    render_list("Observed facts", result["observed_facts"])
    render_list("Recommended actions", result["recommended_actions"])
    render_list("Alternative causes", result["alternative_causes"])
    render_list("Missing information", result["missing_information"])
    render_list("Limitations", result["limitations"])
    with st.expander(f"Evidence ({len(result['evidence_chunks'])})"):
        for chunk in result["evidence_chunks"]:
            st.text(f"{chunk['source']} · lines {chunk['line_start']}-{chunk['line_end']}")
            st.code(chunk["text"], language=None, wrap_lines=True)


def main() -> None:
    st.set_page_config(page_title="RepoGuide", page_icon="🧭", layout="wide")
    st.title("RepoGuide")
    st.markdown(
        "*Ask anything about your codebase. Understand how it works. "
        "See the evidence behind every answer.*"
    )
    client, repo = sidebar()
    chat, learn, ci = st.tabs([TAB_CHAT, TAB_LEARN, TAB_CI], key="main_tabs", on_change="rerun")
    # Chats and learning paths belong to one snapshot on one backend.
    scope = f"{client.base_url}|{repo['repo_id']}|{repo['commit_sha']}" if repo else ""
    for tab, render in ((chat, chat_tab), (learn, learning_tab)):
        with tab:
            if repo:
                st.caption(f"Repository: {esc(repo['name'])}")
                render(client, repo, scope)
            else:
                st.info("Connect or select a repository in the sidebar to begin.")
    with ci:
        diagnosis_tab(client)


main()
