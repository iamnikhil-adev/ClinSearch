"""Unit tests for information retrieval metrics."""

from __future__ import annotations

import math

import pytest

from clinsearch.evaluation.metrics import (
    compute_map_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)


def test_empty_and_zero_k_edge_cases() -> None:
    qrels = {"doc1": 1, "doc2": 2}
    retrieved = ["doc1", "doc2"]

    for fn in (
        compute_recall_at_k,
        compute_precision_at_k,
        compute_mrr_at_k,
        compute_ndcg_at_k,
        compute_map_at_k,
    ):
        assert fn(retrieved, qrels, k=0) == 0.0
        assert fn(retrieved, qrels, k=-1) == 0.0
        assert fn([], qrels, k=5) == 0.0


def test_no_relevant_documents_in_qrels() -> None:
    qrels = {"doc1": 0, "doc2": -1}
    retrieved = ["doc1", "doc2"]

    for fn in (
        compute_recall_at_k,
        compute_precision_at_k,
        compute_mrr_at_k,
        compute_ndcg_at_k,
        compute_map_at_k,
    ):
        assert fn(retrieved, qrels, k=2) == 0.0
        assert fn(retrieved, {}, k=2) == 0.0


def test_zero_hits_retrieved() -> None:
    qrels = {"doc1": 1, "doc2": 2}
    retrieved = ["doc3", "doc4"]

    for fn in (
        compute_recall_at_k,
        compute_precision_at_k,
        compute_mrr_at_k,
        compute_ndcg_at_k,
        compute_map_at_k,
    ):
        assert fn(retrieved, qrels, k=2) == 0.0


def test_hand_calculated_known_values_k1() -> None:
    # 3 relevant targets: doc1 (rel=2), doc2 (rel=1), doc4 (rel=1)
    qrels = {"doc1": 2, "doc2": 1, "doc3": 0, "doc4": 1}
    retrieved = ["doc1", "doc3", "doc2", "doc5", "doc6"]

    assert pytest.approx(compute_recall_at_k(retrieved, qrels, k=1)) == 1.0 / 3.0
    assert pytest.approx(compute_precision_at_k(retrieved, qrels, k=1)) == 1.0
    assert pytest.approx(compute_mrr_at_k(retrieved, qrels, k=1)) == 1.0
    assert pytest.approx(compute_ndcg_at_k(retrieved, qrels, k=1)) == 1.0
    assert pytest.approx(compute_map_at_k(retrieved, qrels, k=1)) == 1.0


def test_hand_calculated_known_values_k3() -> None:
    qrels = {"doc1": 2, "doc2": 1, "doc3": 0, "doc4": 1}
    retrieved = ["doc1", "doc3", "doc2", "doc5", "doc6"]

    # Recall@3: 2 out of 3 relevant
    assert pytest.approx(compute_recall_at_k(retrieved, qrels, k=3)) == 2.0 / 3.0

    # Precision@3: 2 out of 3 retrieved are relevant
    assert pytest.approx(compute_precision_at_k(retrieved, qrels, k=3)) == 2.0 / 3.0

    # MRR@3: first relevant at rank 1 -> 1.0 / 1 = 1.0
    assert pytest.approx(compute_mrr_at_k(retrieved, qrels, k=3)) == 1.0

    # nDCG@3:
    # DCG:
    # rank 1 ("doc1", rel=2): (2^2 - 1) / log2(1+1) = 3.0 / 1.0 = 3.0
    # rank 2 ("doc3", rel=0): 0
    # rank 3 ("doc2", rel=1): (2^1 - 1) / log2(3+1) = 1.0 / 2.0 = 0.5
    # dcg = 3.5
    # IDCG: ideal rels sorted: [2, 1, 1]
    # rank 1: (2^2 - 1) / log2(2) = 3.0
    # rank 2: (2^1 - 1) / log2(3) = 1.0 / math.log2(3)
    # rank 3: (2^1 - 1) / log2(4) = 0.5
    idcg = 3.0 + (1.0 / math.log2(3)) + 0.5
    expected_ndcg = 3.5 / idcg
    assert pytest.approx(compute_ndcg_at_k(retrieved, qrels, k=3)) == expected_ndcg

    # MAP@3:
    # rank 1: hit (doc1) -> precision = 1/1 = 1.0
    # rank 2: miss (doc3)
    # rank 3: hit (doc2) -> precision = 2/3
    # sum = 1.0 + 2/3 = 5/3
    # normalization = min(3, 3) = 3
    # map = (5/3) / 3 = 5/9
    assert pytest.approx(compute_map_at_k(retrieved, qrels, k=3)) == 5.0 / 9.0


def test_mrr_later_hit() -> None:
    qrels = {"doc1": 1}
    retrieved = ["doc_irrelevant", "doc1"]
    assert pytest.approx(compute_mrr_at_k(retrieved, qrels, k=2)) == 0.5
    assert pytest.approx(compute_mrr_at_k(retrieved, qrels, k=1)) == 0.0


def test_perfect_retrieval() -> None:
    qrels = {"d1": 3, "d2": 2, "d3": 1}
    retrieved = ["d1", "d2", "d3"]

    assert pytest.approx(compute_recall_at_k(retrieved, qrels, k=3)) == 1.0
    assert pytest.approx(compute_precision_at_k(retrieved, qrels, k=3)) == 1.0
    assert pytest.approx(compute_mrr_at_k(retrieved, qrels, k=3)) == 1.0
    assert pytest.approx(compute_ndcg_at_k(retrieved, qrels, k=3)) == 1.0
    assert pytest.approx(compute_map_at_k(retrieved, qrels, k=3)) == 1.0
