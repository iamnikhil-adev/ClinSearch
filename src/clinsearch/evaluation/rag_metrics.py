"""End-to-end RAG metrics with deterministic zero-denominator handling."""

from __future__ import annotations

import re
from collections.abc import Sequence

from clinsearch.generation.models import AnswerClaim


def compute_citation_validity(
    citations: Sequence[str],
    supplied_evidence_ids: set[str],
) -> float | None:
    """Compute Citation Validity: fraction of cited IDs that exist in supplied evidence.

    Returns None if citations sequence is empty (undefined denominator).
    """
    if not citations:
        return None

    valid = sum(1 for c in citations if c in supplied_evidence_ids)
    return float(valid / len(citations))


def compute_citation_coverage(
    claims: Sequence[AnswerClaim],
) -> float | None:
    """Compute Citation Coverage: fraction of factual claims with >= 1 citation.

    Returns None if claims sequence is empty (undefined denominator).
    """
    if not claims:
        return None

    covered = sum(1 for c in claims if len(c.citations) > 0)
    return float(covered / len(claims))


def compute_citation_relevance(
    cited_document_ids: Sequence[str],
    expected_document_ids: Sequence[str],
) -> float | None:
    """Compute Citation Relevance: fraction of unique cited documents expected in ground truth.

    Returns None if no documents were cited (undefined denominator).
    """
    unique_cited = set(cited_document_ids)
    if not unique_cited:
        return None

    expected_set = set(expected_document_ids)
    hits = len(unique_cited & expected_set)
    return float(hits / len(unique_cited))


def compute_claim_support_precision(
    claim_citation_pairs: Sequence[tuple[str, str]],
    gold_supporting_chunks: dict[str, set[str]],
    evidence_chunk_map: dict[str, str],
) -> float | None:
    """Compute Claim Support Precision against ground-truth chunk judgments.

    Args:
        claim_citation_pairs: Sequence of (claim_text, cited_evidence_id) pairs.
        gold_supporting_chunks: Mapping of normalized claim_text -> set of supporting chunk_ids.
        evidence_chunk_map: Mapping of run-local evidence_id -> stable chunk_id.

    Returns:
        Fraction of claim citations that point to gold supporting chunks, or None if 0 pairs.
    """
    if not claim_citation_pairs:
        return None

    supported_count = 0
    for claim_text, eid in claim_citation_pairs:
        chunk_id = evidence_chunk_map.get(eid)
        if not chunk_id:
            continue
        gold_chunks = gold_supporting_chunks.get(claim_text.strip().lower(), set())
        if chunk_id in gold_chunks:
            supported_count += 1

    return float(supported_count / len(claim_citation_pairs))


def compute_abstention_accuracy(
    eval_item_response_pairs: Sequence[tuple[bool, bool]],
) -> float | None:
    """Compute Abstention Accuracy: fraction of should_abstain queries where system abstained.

    Args:
        eval_item_response_pairs: Sequence of (should_abstain, did_abstain) booleans.

    Returns:
        Fraction of unanswerable queries correctly abstained, or None if no unanswerable queries.
    """
    unanswerable = [pair for pair in eval_item_response_pairs if pair[0] is True]
    if not unanswerable:
        return None

    correct = sum(1 for should_abstain, did_abstain in unanswerable if did_abstain is True)
    return float(correct / len(unanswerable))


def compute_lexical_overlap_heuristic(
    claim_text: str,
    cited_evidence_texts: Sequence[str],
) -> float | None:
    """Diagnostic heuristic measuring token containment between claim and cited evidence.

    Explicitly labeled as a diagnostic heuristic, not semantic ground truth.
    Returns None if claim text or cited evidence texts are empty.
    """
    if not claim_text.strip() or not cited_evidence_texts:
        return None

    claim_tokens = re.findall(r"\w+", claim_text.lower())
    if not claim_tokens:
        return None

    evidence_token_set: set[str] = set()
    for text in cited_evidence_texts:
        evidence_token_set.update(re.findall(r"\w+", text.lower()))

    if not evidence_token_set:
        return None

    contained_count = sum(1 for t in claim_tokens if t in evidence_token_set)
    return float(contained_count / len(claim_tokens))
