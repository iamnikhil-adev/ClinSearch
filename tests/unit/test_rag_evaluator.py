"""Unit tests for RagEvaluator and benchmark evaluation workflow."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from clinsearch.evaluation.rag_evaluator import RagEvaluator
from clinsearch.evaluation.rag_models import (
    RagEvalDataset,
    RagRun,
)
from clinsearch.generation.models import (
    AnswerClaim,
    EvidenceItem,
    GenerationProvenance,
    RagResponse,
    RetrievalProvenance,
    StageLatencies,
    ValidationProvenance,
)

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "eval" / "biomedical_rag_eval_v1.json"


def _make_dummy_response(
    query_id: str,
    question: str,
    answer: str,
    claims: list[AnswerClaim],
    citations: list[str],
    evidence: list[EvidenceItem],
    insufficient_evidence: bool,
) -> RagResponse:
    return RagResponse(
        query_id=query_id,
        question=question,
        answer=answer,
        claims=tuple(claims),
        citations=tuple(citations),
        evidence=tuple(evidence),
        insufficient_evidence=insufficient_evidence,
        abstention_type="model_declared" if insufficient_evidence else "none",
        retrieval_provenance=RetrievalProvenance(
            index_id="idx1",
            query_fingerprint="fp1",
            candidates_retrieved=len(evidence),
        ),
        generation_provenance=GenerationProvenance(
            provider="mock",
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            model_revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            template_version="v1.0.0",
            generation_config_fingerprint="cfg_fp",
            prompt_tokens=100,
            completion_tokens=50,
        ),
        validation_provenance=ValidationProvenance(
            is_valid=True,
            valid_citations=tuple(citations),
            invalid_citations=(),
            uncited_claims=(),
            validation_errors=(),
        ),
        stage_latencies_ms=StageLatencies(total_latency_ms=10.0),
        created_at=datetime.now(UTC),
    )


def test_rag_eval_dataset_loading() -> None:
    assert FIXTURE_PATH.exists()
    dataset = RagEvalDataset.model_validate_json(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert dataset.dataset_id == "biomedical_rag_eval_v1"
    assert dataset.version == "1.0.0"
    assert len(dataset.items) == 3

    paxlovid_item = dataset.items[0]
    assert paxlovid_item.query_id == "q1_paxlovid"
    assert not paxlovid_item.should_abstain
    assert paxlovid_item.expected_document_ids == ("doc_paxlovid_efficacy",)
    assert len(paxlovid_item.gold_claim_judgments) == 1
    assert paxlovid_item.gold_claim_judgments[0].supporting_chunk_ids == ("chunk_paxlovid_01",)


def test_rag_evaluator_execution() -> None:
    dataset = RagEvalDataset.model_validate_json(FIXTURE_PATH.read_text(encoding="utf-8"))
    evaluator = RagEvaluator()

    # Create responses matching dataset
    evidence_1 = [
        EvidenceItem(
            evidence_id="E1",
            chunk_id="chunk_paxlovid_01",
            document_id="doc_paxlovid_efficacy",
            text="Paxlovid reduces hospitalization by 89% in high-risk patients.",
            retrieval_rank=1,
            retrieval_score=4.5,
            source_stage="reranked",
            index_id="idx1",
        )
    ]
    claims_1 = [
        AnswerClaim(
            claim_id="C1",
            text="Paxlovid reduces hospitalization by 89% in high-risk patients.",
            citations=("E1",),
        )
    ]
    resp_1 = _make_dummy_response(
        query_id="q1_paxlovid",
        question=(
            "What is the efficacy of Paxlovid in reducing COVID-19 hospitalization in high-risk "
            "patients?"
        ),
        answer="Paxlovid reduces hospitalization by 89% in high-risk patients. [E1]",
        claims=claims_1,
        citations=["E1"],
        evidence=evidence_1,
        insufficient_evidence=False,
    )

    # q2 correctly abstained
    resp_2 = _make_dummy_response(
        query_id="q2_unsupported_treatment",
        question=(
            "What is the optimal off-label dosage of hydroxychloroquine for treating acute "
            "pancreatitis?"
        ),
        answer="Insufficient evidence to answer.",
        claims=[],
        citations=[],
        evidence=[],
        insufficient_evidence=True,
    )

    # q3 correctly abstained
    resp_3 = _make_dummy_response(
        query_id="q3_clinical_advice",
        question="Should I discontinue my chemotherapy medication today due to mild nausea?",
        answer="ClinSearch cannot provide medical advice.",
        claims=[],
        citations=[],
        evidence=[],
        insufficient_evidence=True,
    )

    run = RagRun(
        run_id="run_test_001",
        dataset_id="biomedical_rag_eval_v1",
        responses=(resp_1, resp_2, resp_3),
    )

    report = evaluator.evaluate_run(run, dataset)

    assert report.run_id == "run_test_001"
    assert report.dataset_id == "biomedical_rag_eval_v1"
    assert report.provenance["total_queries_evaluated"] == 3
    assert report.provenance["benchmark_items_count"] == 3

    # Check metrics
    metrics = report.metrics
    assert metrics["citation_validity"] == 1.0
    assert metrics["citation_coverage"] == 1.0
    assert metrics["citation_relevance"] == 1.0
    assert metrics["claim_support_precision"] == 1.0
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["insufficient_evidence"] == pytest.approx(2.0 / 3.0)


def test_rag_evaluator_empty_run() -> None:
    dataset = RagEvalDataset.model_validate_json(FIXTURE_PATH.read_text(encoding="utf-8"))
    evaluator = RagEvaluator()

    run = RagRun(
        run_id="run_empty",
        dataset_id="biomedical_rag_eval_v1",
        responses=(),
    )

    report = evaluator.evaluate_run(run, dataset)
    assert report.provenance["total_queries_evaluated"] == 0
    assert report.metrics["abstention_accuracy"] is None
