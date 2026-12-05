"""The retrieval evaluation runs offline, and its ground truth and metrics are sound."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.fixture_repo import FILES
from eval.repo_eval import (
    MODES,
    build_index,
    format_report,
    load_dataset,
    run_evaluation,
    score,
)

CATEGORIES = {"overview", "symbol", "identifier", "flow", "dependency", "ci"}


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return run_evaluation(tmp_path_factory.mktemp("eval"))


def test_dataset_covers_every_category_with_real_ground_truth(tmp_path: Path) -> None:
    questions = load_dataset()
    assert 12 <= len(questions) <= 15
    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["category"] for q in questions} == CATEGORIES
    assert any(q.get("uses_failing_log") for q in questions)
    repo_id, _repos, index = build_index(tmp_path)
    chunks = index.load_chunks(repo_id)
    names = {str(c["symbol_name"]).split(".")[-1] for c in chunks}
    for question in questions:
        assert question["file_paths"] and set(question["file_paths"]) <= set(FILES)
        assert set(question["symbols"]) <= names, question["id"]


def test_score_against_hand_computed_values() -> None:
    metrics = score(["x", "a", "y", "z", "w", "b"], {"a", "b"})
    assert metrics["recall@5"] == 0.5
    assert metrics["mrr"] == 0.5
    assert metrics["ndcg@5"] == pytest.approx(0.386853, abs=1e-6)
    assert metrics["context_recall"] == 1.0
    assert score([], {"a"})["mrr"] == 0.0


def test_metrics_are_in_range_for_every_mode(result: dict) -> None:
    assert set(result["overall"]) == set(MODES)
    for row in result["per_question"]:
        for metrics in row["modes"].values():
            for name in ("recall@5", "mrr", "ndcg@5", "context_recall"):
                assert 0.0 <= metrics[name] <= 1.0
    assert json.dumps(result)
    assert "LocalEmbeddingProvider" in format_report(result)


def test_every_fabricated_citation_is_rejected(result: dict) -> None:
    counts = result["citations"]
    assert counts["fabricated_total"] > 0 and counts["valid_total"] > 0
    assert counts["fabricated_rejected"] == counts["fabricated_total"]
    assert counts["valid_accepted"] == counts["valid_total"]


def test_multihop_does_not_lose_recall_on_flow_questions(result: dict) -> None:
    flows = [r["modes"] for r in result["per_question"] if r["category"] == "flow"]
    assert flows
    for modes in flows:
        for name in ("recall@5", "context_recall"):
            assert modes["multihop"][name] >= modes["hybrid"][name]
