"""Unit tests for RAG metrics with deterministic zero-denominator handling."""

from __future__ import annotations

import pytest

from clinsearch.evaluation.rag_metrics import (
    compute_abstention_accuracy,
    compute_citation_coverage,
    compute_citation_relevance,
    compute_citation_validity,
    compute_claim_support_precision,
    compute_lexical_overlap_heuristic,
)
from clinsearch.generation.models import AnswerClaim


def test_citation_validity() -> None:
    supplied = {"E1", "E2", "E3"}

    # Perfect validity
    assert compute_citation_validity(["E1", "E2"], supplied) == 1.0
    # Half valid
    assert compute_citation_validity(["E1", "E99"], supplied) == 0.5
    # Zero valid
    assert compute_citation_validity(["E88", "E99"], supplied) == 0.0
    # Zero denominator returns None
    assert compute_citation_validity([], supplied) is None


def test_citation_coverage() -> None:
    claims = [
        AnswerClaim(claim_id="C1", text="Claim 1", citations=("E1",)),
        AnswerClaim(claim_id="C2", text="Claim 2", citations=("E2", "E3")),
    ]
    assert compute_citation_coverage(claims) == 1.0

    partial_claims = [
        AnswerClaim(claim_id="C1", text="Claim 1", citations=("E1",)),
        AnswerClaim(claim_id="C2", text="Claim 2", citations=()),
    ]
    assert compute_citation_coverage(partial_claims) == 0.5

    uncited_claims = [
        AnswerClaim(claim_id="C1", text="Claim 1", citations=()),
    ]
    assert compute_citation_coverage(uncited_claims) == 0.0

    # Zero denominator returns None
    assert compute_citation_coverage([]) is None


def test_citation_relevance() -> None:
    expected = ["pmid_100", "pmid_200"]

    # Perfect relevance
    assert compute_citation_relevance(["pmid_100", "pmid_200"], expected) == 1.0
    # Partial relevance
    assert compute_citation_relevance(["pmid_100", "pmid_999"], expected) == 0.5
    # Deduplication in cited list
    assert compute_citation_relevance(["pmid_100", "pmid_100"], expected) == 1.0
    # Zero relevance
    assert compute_citation_relevance(["pmid_888", "pmid_999"], expected) == 0.0
    # Zero denominator returns None
    assert compute_citation_relevance([], expected) is None


def test_claim_support_precision() -> None:
    evidence_chunk_map = {"E1": "chunk_A", "E2": "chunk_B", "E3": "chunk_C"}
    gold_chunks = {
        "aspirin relieves headache.": {"chunk_A", "chunk_X"},
        "ibuprofen reduces fever.": {"chunk_B"},
    }

    pairs = [
        ("Aspirin relieves headache.", "E1"),
        ("Ibuprofen reduces fever.", "E2"),
    ]
    # Both supported
    assert compute_claim_support_precision(pairs, gold_chunks, evidence_chunk_map) == 1.0

    partial_pairs = [
        ("Aspirin relieves headache.", "E1"),  # supported
        ("Ibuprofen reduces fever.", "E3"),  # chunk_C not in {"chunk_B"}
    ]
    assert compute_claim_support_precision(partial_pairs, gold_chunks, evidence_chunk_map) == 0.5

    # Evidence ID not in map
    unmapped_pairs = [
        ("Aspirin relieves headache.", "E99"),
    ]
    assert compute_claim_support_precision(unmapped_pairs, gold_chunks, evidence_chunk_map) == 0.0

    # Zero denominator returns None
    assert compute_claim_support_precision([], gold_chunks, evidence_chunk_map) is None


def test_abstention_accuracy() -> None:
    # 2 unanswerable items: 1 correctly abstained, 1 incorrectly answered
    pairs = [
        (True, True),  # should abstain, did abstain -> correct
        (True, False),  # should abstain, did not abstain -> incorrect
        (False, False),  # answerable, answered -> ignored by abstention accuracy
    ]
    assert compute_abstention_accuracy(pairs) == 0.5

    all_correct = [(True, True), (False, False)]
    assert compute_abstention_accuracy(all_correct) == 1.0

    # No unanswerable queries -> zero denominator returns None
    no_unanswerable = [(False, False), (False, True)]
    assert compute_abstention_accuracy(no_unanswerable) is None
    assert compute_abstention_accuracy([]) is None


def test_lexical_overlap_heuristic() -> None:
    claim = "pembrolizumab improves overall survival"
    evidence = [
        "Clinical trials showed pembrolizumab significantly improves overall survival in NSCLC."
    ]
    score = compute_lexical_overlap_heuristic(claim, evidence)
    assert score is not None
    assert pytest.approx(score) == 1.0

    partial_claim = "pembrolizumab improves hypertension"
    score_partial = compute_lexical_overlap_heuristic(partial_claim, evidence)
    assert score_partial is not None
    assert pytest.approx(score_partial) == 2.0 / 3.0

    # Empty inputs return None
    assert compute_lexical_overlap_heuristic("", evidence) is None
    assert compute_lexical_overlap_heuristic("   ", evidence) is None
    assert compute_lexical_overlap_heuristic(claim, []) is None
    assert compute_lexical_overlap_heuristic("!@#$%", evidence) is None
