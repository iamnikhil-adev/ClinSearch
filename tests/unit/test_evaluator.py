"""Unit tests for retrieval evaluation and reporting."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from clinsearch.evaluation.datasets import dump_qrels_to_json, load_qrels_from_json
from clinsearch.evaluation.evaluator import RetrievalEvaluator
from clinsearch.evaluation.exceptions import InvalidQrelsError
from clinsearch.evaluation.models import (
    EvaluationReport,
    QrelItem,
    QrelsDataset,
    RetrievalRun,
)
from clinsearch.evaluation.reports import format_evaluation_report, save_evaluation_report
from clinsearch.retrieval.models import FusedCandidate, RetrievalResult


def _make_candidate(chunk_id: str, document_id: str, rank: int) -> FusedCandidate:
    return FusedCandidate(
        chunk_id=chunk_id,
        document_id=document_id,
        fusion_score=1.0 / rank,
        fusion_rank=rank,
        in_dense=True,
        in_lexical=True,
        dense_score=1.0,
        dense_rank=rank,
        lexical_score=1.0,
        lexical_rank=rank,
    )


def test_qrels_duplicate_rejection() -> None:
    # Same query_id and target_id -> must raise InvalidQrelsError
    with pytest.raises(InvalidQrelsError, match="Duplicate relevance judgment"):
        QrelsDataset(
            dataset_id="test_ds",
            version="1.0.0",
            qrels=(
                QrelItem(query_id="q1", target_id="doc_a", relevance=1),
                QrelItem(query_id="q1", target_id="doc_a", relevance=2),
            ),
        )


def test_qrels_valid_unique() -> None:
    ds = QrelsDataset(
        dataset_id="test_ds",
        version="1.0.0",
        qrels=(
            QrelItem(query_id="q1", target_id="doc_a", relevance=1),
            QrelItem(query_id="q1", target_id="doc_b", relevance=2),
            QrelItem(query_id="q2", target_id="doc_a", relevance=1),
        ),
    )
    mapping = ds.get_query_qrels()
    assert mapping["q1"] == {"doc_a": 1, "doc_b": 2}
    assert mapping["q2"] == {"doc_a": 1}


def test_evaluator_document_projection_deduplication() -> None:
    # 3 retrieved chunks: chunk 1 (doc_a), chunk 2 (doc_a), chunk 3 (doc_b)
    # Target document qrels: doc_a is relevant (1), doc_b is not.
    candidates = (
        _make_candidate("c1", "doc_a", 1),
        _make_candidate("c2", "doc_a", 2),
        _make_candidate("c3", "doc_b", 3),
    )
    result = RetrievalResult(
        query_id="q1",
        query_text="query 1",
        query_config_fingerprint="fp1",
        index_id="idx1",
        fusion_strategy="HYBRID_RRF",
        reranker_model_id=None,
        reranker_model_revision=None,
        reranker_config_fingerprint=None,
        candidates=candidates,
        stage_latencies_ms={},
        created_at=datetime.now(UTC),
    )
    run = RetrievalRun(run_id="run_1", dataset_id="ds_1", results=(result,))

    qrels = QrelsDataset(
        dataset_id="ds_1",
        qrels=(QrelItem(query_id="q1", target_id="doc_a", relevance=1),),
    )

    evaluator = RetrievalEvaluator(k_values=[1, 2, 5])
    report = evaluator.evaluate_run(run, qrels, projection_mode="document")

    # In document projection:
    # Projected targets: ["doc_a", "doc_b"] (length 2, not 3)
    # doc_a is at rank 1.
    # Recall@1 = 1.0 (doc_a retrieved)
    # Precision@1 = 1.0
    # Precision@2 = 1 / 2 = 0.5 (doc_a hit, doc_b miss)
    q1_metrics = report.per_query_metrics["q1"]
    assert pytest.approx(q1_metrics["recall@1"]) == 1.0
    assert pytest.approx(q1_metrics["precision@1"]) == 1.0
    assert pytest.approx(q1_metrics["precision@2"]) == 0.5
    assert pytest.approx(q1_metrics["mrr@1"]) == 1.0
    assert pytest.approx(q1_metrics["ndcg@1"]) == 1.0


def test_evaluator_chunk_projection() -> None:
    candidates = (
        _make_candidate("c1", "doc_a", 1),
        _make_candidate("c2", "doc_a", 2),
    )
    result = RetrievalResult(
        query_id="q1",
        query_text="query 1",
        query_config_fingerprint="fp1",
        index_id="idx1",
        fusion_strategy="HYBRID_RRF",
        reranker_model_id=None,
        reranker_model_revision=None,
        reranker_config_fingerprint=None,
        candidates=candidates,
        stage_latencies_ms={},
        created_at=datetime.now(UTC),
    )
    run = RetrievalRun(run_id="run_chunk", dataset_id="ds_chunk", results=(result,))

    # Judgments at chunk level: c2 is relevant, c1 is not
    qrels = QrelsDataset(
        dataset_id="ds_chunk",
        judgment_level="chunk",
        qrels=(QrelItem(query_id="q1", target_id="c2", relevance=1),),
    )

    evaluator = RetrievalEvaluator(k_values=[1, 2])
    report = evaluator.evaluate_run(run, qrels, projection_mode="chunk")

    q1_metrics = report.per_query_metrics["q1"]
    assert pytest.approx(q1_metrics["recall@1"]) == 0.0
    assert pytest.approx(q1_metrics["recall@2"]) == 1.0
    assert pytest.approx(q1_metrics["mrr@1"]) == 0.0
    assert pytest.approx(q1_metrics["mrr@2"]) == 0.5


def test_fixture_dataset_loading_and_dumping(tmp_path: Path) -> None:
    fixture_path = Path("tests/fixtures/eval/biomedical_qrels_v1.json")
    assert fixture_path.exists()

    dataset = load_qrels_from_json(fixture_path)
    assert dataset.dataset_id == "clinsearch_eval_v1"
    assert len(dataset.qrels) == 5

    out_file = tmp_path / "dumped_qrels.json"
    dump_qrels_to_json(dataset, out_file)
    assert out_file.exists()

    reloaded = load_qrels_from_json(out_file)
    assert reloaded.dataset_id == dataset.dataset_id
    assert len(reloaded.qrels) == len(dataset.qrels)


def test_report_formatting_and_saving(tmp_path: Path) -> None:
    report = EvaluationReport(
        report_id="rep_123",
        run_id="run_abc",
        dataset_id="benchmark_v1",
        dataset_version="1.0.0",
        judgment_level="document",
        projection_mode="document",
        metrics={"recall@5": 0.85, "ndcg@5": 0.78},
        per_query_metrics={"q1": {"recall@5": 0.85, "ndcg@5": 0.78}},
        provenance={"k_values": [5]},
        created_at=datetime.now(UTC),
    )

    formatted = format_evaluation_report(report)
    assert "Evaluation Report: rep_123" in formatted
    assert "Run ID:            run_abc" in formatted
    assert "recall@5" in formatted
    assert "0.8500" in formatted

    save_path = tmp_path / "report.json"
    save_evaluation_report(report, save_path)
    assert save_path.exists()
    assert '"report_id": "rep_123"' in save_path.read_text(encoding="utf-8")


def test_evaluator_empty_run() -> None:
    evaluator = RetrievalEvaluator()
    run = RetrievalRun(run_id="run_empty", dataset_id="ds_empty", results=())
    qrels = QrelsDataset(dataset_id="ds_empty", qrels=())
    report = evaluator.evaluate_run(run, qrels)
    assert report.metrics == {}
    assert report.per_query_metrics == {}


def test_qrels_and_run_coercion() -> None:
    # None coercion
    ds_none = QrelsDataset(dataset_id="ds", qrels=None)  # type: ignore[arg-type]
    assert ds_none.qrels == ()

    item = QrelItem(query_id="q1", target_id="d1", relevance=1)
    ds_single = QrelsDataset(dataset_id="ds", qrels=item)  # type: ignore[arg-type]
    assert ds_single.qrels == (item,)

    run_none = RetrievalRun(run_id="r1", dataset_id="ds", results=None)  # type: ignore[arg-type]
    assert run_none.results == ()

    res = RetrievalResult(
        query_id="q1",
        query_text="t",
        query_config_fingerprint="fp",
        index_id="idx",
        fusion_strategy="HYBRID_RRF",
        created_at=datetime.now(UTC),
    )
    run_single = RetrievalRun(run_id="r1", dataset_id="ds", results=res)  # type: ignore[arg-type]
    assert run_single.results == (res,)
