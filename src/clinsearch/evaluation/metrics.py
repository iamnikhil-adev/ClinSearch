"""Deterministic implementations of standard information retrieval metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence


def compute_recall_at_k(
    retrieved_targets: Sequence[str],
    qrels_for_query: dict[str, int],
    k: int,
) -> float:
    """Compute Recall@K for a single query.

    Graded relevance semantic: Any judgment with relevance > 0 is considered relevant.

    Args:
        retrieved_targets: Ordered sequence of retrieved target IDs.
        qrels_for_query: Mapping of target_id -> relevance score.
        k: Cutoff rank depth.

    Returns:
        Fraction of total relevant items retrieved in top-k (in [0.0, 1.0]).
        If there are zero relevant items in qrels, returns 0.0.
    """
    if k <= 0:
        return 0.0

    relevant_targets = {tid for tid, rel in qrels_for_query.items() if rel > 0}
    if not relevant_targets:
        return 0.0

    top_k_retrieved = set(retrieved_targets[:k])
    hits = len(top_k_retrieved & relevant_targets)
    return float(hits / len(relevant_targets))


def compute_precision_at_k(
    retrieved_targets: Sequence[str],
    qrels_for_query: dict[str, int],
    k: int,
) -> float:
    """Compute Precision@K for a single query.

    Graded relevance semantic: Any judgment with relevance > 0 is considered relevant.

    Args:
        retrieved_targets: Ordered sequence of retrieved target IDs.
        qrels_for_query: Mapping of target_id -> relevance score.
        k: Cutoff rank depth.

    Returns:
        Fraction of top-k retrieved items that are relevant (in [0.0, 1.0]).
    """
    if k <= 0:
        return 0.0

    top_k_retrieved = retrieved_targets[:k]
    if not top_k_retrieved:
        return 0.0

    hits = sum(1 for tid in top_k_retrieved if qrels_for_query.get(tid, 0) > 0)
    return float(hits / k)


def compute_mrr_at_k(
    retrieved_targets: Sequence[str],
    qrels_for_query: dict[str, int],
    k: int,
) -> float:
    """Compute Mean Reciprocal Rank (MRR@K) for a single query.

    Graded relevance semantic: First retrieved result with relevance > 0 establishes
    the reciprocal rank.

    Args:
        retrieved_targets: Ordered sequence of retrieved target IDs.
        qrels_for_query: Mapping of target_id -> relevance score.
        k: Cutoff rank depth.

    Returns:
        Reciprocal rank 1.0 / rank of the first relevant item in top-k, or 0.0 if none.
    """
    if k <= 0:
        return 0.0

    for rank_idx, tid in enumerate(retrieved_targets[:k]):
        if qrels_for_query.get(tid, 0) > 0:
            return float(1.0 / (rank_idx + 1))

    return 0.0


def compute_ndcg_at_k(
    retrieved_targets: Sequence[str],
    qrels_for_query: dict[str, int],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (nDCG@K) for a single query.

    Graded relevance semantic: Uses graded relevance values directly in the numerator:
        gain = 2^rel - 1
        discount = log2(rank + 1)

    Args:
        retrieved_targets: Ordered sequence of retrieved target IDs.
        qrels_for_query: Mapping of target_id -> relevance score.
        k: Cutoff rank depth.

    Returns:
        nDCG@K score in [0.0, 1.0]. If ideal DCG is 0.0, returns 0.0.
    """
    if k <= 0:
        return 0.0

    # Compute Discounted Cumulative Gain (DCG)
    dcg = 0.0
    for rank_idx, tid in enumerate(retrieved_targets[:k]):
        rel = qrels_for_query.get(tid, 0)
        if rel > 0:
            gain = (2**rel) - 1.0
            discount = math.log2(rank_idx + 2.0)  # log2(1 + 1) = 1.0 for rank 1
            dcg += gain / discount

    # Compute Ideal Discounted Cumulative Gain (IDCG)
    all_relevant = sorted([rel for rel in qrels_for_query.values() if rel > 0], reverse=True)
    ideal_top_k = all_relevant[:k]
    if not ideal_top_k:
        return 0.0

    idcg = 0.0
    for rank_idx, rel in enumerate(ideal_top_k):
        gain = (2**rel) - 1.0
        discount = math.log2(rank_idx + 2.0)
        idcg += gain / discount

    if idcg == 0.0:
        return 0.0

    return float(dcg / idcg)


def compute_map_at_k(
    retrieved_targets: Sequence[str],
    qrels_for_query: dict[str, int],
    k: int,
) -> float:
    """Compute Mean Average Precision (MAP@K) for a single query.

    Graded relevance semantic: Any judgment with relevance > 0 is considered relevant.
    Calculates the average of Precision@j at each relevant retrieval rank j <= k,
    normalized by min(total_relevant, k).

    Args:
        retrieved_targets: Ordered sequence of retrieved target IDs.
        qrels_for_query: Mapping of target_id -> relevance score.
        k: Cutoff rank depth.

    Returns:
        Average precision at k in [0.0, 1.0]. If no relevant items exist, returns 0.0.
    """
    if k <= 0:
        return 0.0

    relevant_targets = {tid for tid, rel in qrels_for_query.items() if rel > 0}
    if not relevant_targets:
        return 0.0

    hits = 0
    precisions_sum = 0.0

    for rank_idx, tid in enumerate(retrieved_targets[:k]):
        if tid in relevant_targets:
            hits += 1
            precisions_sum += hits / (rank_idx + 1)

    normalization = min(len(relevant_targets), k)
    if normalization == 0:
        return 0.0

    return float(precisions_sum / normalization)
