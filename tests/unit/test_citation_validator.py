"""Unit tests for CitationValidator consistency and phantom citation detection."""

from __future__ import annotations

from clinsearch.generation.citation import CitationValidator
from clinsearch.generation.models import AnswerClaim, EvidenceItem, GeneratedAnswer


def _make_evidence(eid: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=eid,
        chunk_id=f"chunk_{eid}",
        document_id=f"doc_{eid}",
        text=f"Text for {eid}",
        retrieval_rank=int(eid[1:]),
        retrieval_score=1.0,
        source_stage="reranked",
        index_id="idx1",
    )


def test_valid_citations() -> None:
    evidence = (_make_evidence("E1"), _make_evidence("E2"))
    answer = GeneratedAnswer(
        answer_text="Paxlovid reduces hospitalization [E1, E2].",
        claims=(
            AnswerClaim(claim_id="C1", text="Statement 1", citations=("E1",)),
            AnswerClaim(claim_id="C2", text="Statement 2", citations=("E2",)),
        ),
        citations_used=("E1", "E2"),
        insufficient_evidence=False,
    )
    result = CitationValidator.validate(answer, evidence)
    assert result.is_valid is True
    assert result.valid_citations == ("E1", "E2")
    assert result.invalid_citations == ()
    assert result.uncited_claims == ()
    assert result.validation_errors == ()


def test_invalid_unsupplied_citation() -> None:
    evidence = (_make_evidence("E1"),)
    answer = GeneratedAnswer(
        answer_text="Some text",
        claims=(AnswerClaim(claim_id="C1", text="Statement 1", citations=("E1", "E999")),),
        citations_used=("E1", "E999"),
        insufficient_evidence=False,
    )
    result = CitationValidator.validate(answer, evidence)
    assert result.is_valid is False
    assert "E999" in result.invalid_citations


def test_inconsistent_citations_used_discrepancy() -> None:
    evidence = (_make_evidence("E1"), _make_evidence("E2"))
    # Claim cites E1, but citations_used declares E2
    answer = GeneratedAnswer(
        answer_text="Some text",
        claims=(AnswerClaim(claim_id="C1", text="Statement 1", citations=("E1",)),),
        citations_used=("E2",),
        insufficient_evidence=False,
    )
    result = CitationValidator.validate(answer, evidence)
    assert result.is_valid is False
    assert any("missing from citations_used" in err for err in result.validation_errors)
    assert any("never cited by any claim" in err for err in result.validation_errors)


def test_uncited_claim_when_not_insufficient_evidence() -> None:
    evidence = (_make_evidence("E1"),)
    answer = GeneratedAnswer(
        answer_text="Some text",
        claims=(AnswerClaim(claim_id="C1", text="Statement 1", citations=()),),
        citations_used=(),
        insufficient_evidence=False,
    )
    result = CitationValidator.validate(answer, evidence)
    assert result.is_valid is False
    assert result.uncited_claims == ("C1",)


def test_defensive_phantom_inline_scan() -> None:
    evidence = (_make_evidence("E1"),)
    # answer_text contains [E999] which is not in supplied evidence
    answer = GeneratedAnswer(
        answer_text="Paxlovid reduces mortality [E999].",
        claims=(AnswerClaim(claim_id="C1", text="Paxlovid reduces mortality", citations=("E1",)),),
        citations_used=("E1",),
        insufficient_evidence=False,
    )
    result = CitationValidator.validate(answer, evidence)
    assert result.is_valid is False
    assert "E999" in result.invalid_citations
    assert any("Phantom inline citation '[E999]'" in err for err in result.validation_errors)


def test_defensive_phantom_inline_scan_e0() -> None:
    evidence = (_make_evidence("E1"),)
    # answer_text contains [E0] which is non-existent
    answer = GeneratedAnswer(
        answer_text="Paxlovid reduces mortality [E0].",
        claims=(AnswerClaim(claim_id="C1", text="Paxlovid reduces mortality", citations=("E1",)),),
        citations_used=("E1",),
        insufficient_evidence=False,
    )
    result = CitationValidator.validate(answer, evidence)
    assert result.is_valid is False
    assert "E0" in result.invalid_citations
    assert any("Phantom inline citation '[E0]'" in err for err in result.validation_errors)
