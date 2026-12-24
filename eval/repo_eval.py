"""Measure RepoGuide's retrieval and citation checking on a fixed fixture repository.

Run with ``python -m eval.repo_eval`` (add ``--json`` for machine-readable output).

Everything happens in a temporary directory with ``LocalEmbeddingProvider``, a hashed
bag-of-tokens embedder. It is offline and deterministic but NOT semantic, so the hybrid
and multihop numbers are a baseline, not what ``gemini-embedding-001`` would score.

All three modes run through ``ask_repository``, the same code the ``/ask`` route uses,
with a stub in place of the language model. Metrics are computed on distinct files in
the order their first chunk was retrieved.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from app.indexing.embeddings import LocalEmbeddingProvider
from app.indexing.service import SearchHit, index_repository
from app.indexing.store import IndexStore
from app.ingest.service import ingest_upload
from app.ingest.store import RepoStore
from app.processing.service import process_repository
from app.processing.store import ProcessingStore
from app.qa.citations import verify_citations
from app.qa.llm import AnswerProvider
from app.qa.models import AskRequest, RawAnswer
from app.qa.multihop import to_hit
from app.qa.service import ask_repository
from eval.fixture_repo import FAILING_LOG, FILES

DATASET = Path(__file__).with_name("repo_qa_dataset.json")
TOP_K = 8  # chunks per query: the /ask default
CUTOFF = 5
MODES: dict[str, dict[str, Any]] = {
    "lexical": {"search_mode": "lexical", "enable_multihop": False},
    "hybrid": {"search_mode": "hybrid", "enable_multihop": False},
    "multihop": {"search_mode": "hybrid", "enable_multihop": True},
}
METRICS = ("recall@5", "mrr", "ndcg@5", "context_recall", "context_files")


class _NoModel(AnswerProvider):
    """Retrieval is what is measured; no answer is generated."""

    @property
    def model_name(self) -> str:
        return "none"

    def generate_answer(
        self, system_prompt: str, user_prompt: str, response_schema: object = None
    ) -> RawAnswer:
        return RawAnswer(answer="not evaluated")


# ---------------------------------------------------------------- metrics


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    """Binary-relevance file metrics. ``context_*`` cover everything retrieved."""
    top = ranked[:CUTOFF]
    first = next((rank for rank, path in enumerate(ranked, 1) if path in relevant), None)
    dcg = sum(1 / math.log2(rank + 1) for rank, path in enumerate(top, 1) if path in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), CUTOFF) + 1))
    return {
        "recall@5": len(relevant & set(top)) / len(relevant),
        "mrr": 1 / first if first else 0.0,
        "ndcg@5": dcg / ideal,
        "context_recall": len(relevant & set(ranked)) / len(relevant),
        "context_files": float(len(ranked)),
    }


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: sum(row[name] for row in rows) / len(rows) for name in METRICS}


# ---------------------------------------------------------------- setup


def _fixture_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, text in sorted(FILES.items()):
            # A fixed timestamp keeps the snapshot hash, and so every run, identical.
            info = zipfile.ZipInfo(f"acme-portal/{path}", date_time=(2020, 1, 1, 0, 0, 0))
            archive.writestr(info, text)
    return buffer.getvalue()


def build_index(work_dir: Path) -> tuple[int, RepoStore, IndexStore]:
    """Ingest, process and index the fixture into a database under ``work_dir``."""
    database = work_dir / "repos.db"
    repos = RepoStore(database)
    processing = ProcessingStore(database)
    index = IndexStore(database)
    summary = ingest_upload(io.BytesIO(_fixture_zip()), "acme-portal.zip", None, repos)
    process_repository(summary.repo_id, repos, processing)
    index_repository(summary.repo_id, LocalEmbeddingProvider(), repo_store=repos, index_store=index)
    return summary.repo_id, repos, index


def load_dataset() -> list[dict[str, Any]]:
    return json.loads(DATASET.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- citation checks


def check_citations(hits: list[SearchHit], repo_id: int, commit_sha: str) -> dict[str, int]:
    """Cite every chunk truthfully, then in each fabricated way, and count the verdicts."""
    counts = {"valid_total": 0, "valid_accepted": 0, "fabricated_total": 0,
              "fabricated_rejected": 0}

    def accepted(citation: dict[str, object]) -> bool:
        verified, _dropped = verify_citations(
            [citation], hits, repo_id=repo_id, commit_sha=commit_sha
        )
        return bool(verified)

    for hit in hits:
        lines = hit.content.split("\n")
        offset, text = next((i, line) for i, line in enumerate(lines) if line.strip())
        number = hit.start_line + offset
        good: dict[str, object] = {
            "chunk_id": hit.chunk_id, "file_path": hit.file_path,
            "start_line": number, "end_line": number, "quote": text,
        }
        whole = {**good, "start_line": hit.start_line, "end_line": hit.end_line,
                 "quote": hit.content}
        for citation in (good, whole):
            counts["valid_total"] += 1
            counts["valid_accepted"] += accepted(citation)
        beyond = hit.end_line + 1
        fabricated = [
            {**good, "file_path": "backend/invented.py"},
            {**good, "start_line": beyond, "end_line": beyond},
            {**good, "start_line": 0},
            {**good, "quote": "def invented_function(): pass"},
            {**good, "quote": ""},
            {**good, "chunk_id": "0" * 64},
            {**good, "start_line": str(number)},
        ]
        for citation in fabricated:
            counts["fabricated_total"] += 1
            counts["fabricated_rejected"] += not accepted(citation)
    return counts


# ---------------------------------------------------------------- run


def run_evaluation(work_dir: Path) -> dict[str, Any]:
    repo_id, repos, index = build_index(work_dir)
    questions = load_dataset()
    provider = LocalEmbeddingProvider()
    per_question: list[dict[str, Any]] = []
    for item in questions:
        relevant = set(item["file_paths"])
        row: dict[str, Any] = {"id": item["id"], "category": item["category"], "modes": {}}
        for mode, options in MODES.items():
            request = AskRequest(
                question=item["question"],
                error_log=FAILING_LOG if item.get("uses_failing_log") else None,
                top_k=TOP_K,
                **options,
            )
            response = ask_repository(
                repo_id, request, repo_store=repos, index_store=index,
                answer_provider=_NoModel(), embedding_provider=provider,
            )
            ranked = list(dict.fromkeys(e.file_path for e in response.retrieved_evidence))
            row["modes"][mode] = {**score(ranked, relevant), "ranked_files": ranked}
        per_question.append(row)

    categories = list(dict.fromkeys(q["category"] for q in questions))
    hits = [to_hit(chunk, []) for chunk in index.load_chunks(repo_id)]
    commit_sha = str(repos.get_repo(repo_id)["commit_sha"])  # type: ignore[index]
    return {
        "embedding_model": provider.model_name,
        "questions": len(questions),
        "files": len(FILES),
        "chunks": len(hits),
        "top_k": TOP_K,
        "overall": {m: _mean([r["modes"][m] for r in per_question]) for m in MODES},
        "by_category": {
            category: {
                m: _mean([r["modes"][m] for r in per_question if r["category"] == category])
                for m in MODES
            }
            for category in categories
        },
        "citations": check_citations(hits, repo_id, commit_sha),
        "per_question": per_question,
    }


def format_report(result: dict[str, Any]) -> str:
    c = result["citations"]
    size = (
        f"{result['questions']} questions, {result['files']} files, {result['chunks']} chunks, "
        f"top_k={result['top_k']} chunks per query"
    )
    verdicts = (
        f"Citations: {c['valid_accepted']}/{c['valid_total']} valid accepted, "
        f"{c['fabricated_rejected']}/{c['fabricated_total']} fabricated rejected"
    )
    lines = [
        "RepoGuide retrieval evaluation (offline)",
        f"Embeddings: {result['embedding_model']} (LocalEmbeddingProvider, not semantic)",
        size,
        "",
        f"{'mode':<10}{'Recall@5':>10}{'MRR':>8}{'nDCG@5':>9}{'CtxRecall':>11}{'CtxFiles':>10}",
    ]
    for mode, m in result["overall"].items():
        lines.append(
            f"{mode:<10}{m['recall@5']:>10.3f}{m['mrr']:>8.3f}{m['ndcg@5']:>9.3f}"
            f"{m['context_recall']:>11.3f}{m['context_files']:>10.1f}"
        )
    lines += ["", "Recall@5 / context recall by category",
              f"{'category':<12}" + "".join(f"{mode:>16}" for mode in MODES)]
    for category, modes in result["by_category"].items():
        cells = "".join(
            f"{m['recall@5']:>8.3f} /{m['context_recall']:>6.3f}" for m in modes.values()
        )
        lines.append(f"{category:<12}{cells}")
    lines += [
        "",
        verdicts,
        "CtxRecall/CtxFiles: everything handed to the model, including 1-hop expansion.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="repoguide-eval-", ignore_cleanup_errors=True) as tmp:
        result = run_evaluation(Path(tmp))
    print(json.dumps(result, indent=2) if args.json else format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
