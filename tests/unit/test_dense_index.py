"""Unit tests for FaissDenseIndex.

Tests build validation (normalization invariant, non-finite values, zero-norm,
duplicate chunk IDs), search determinism (tie-breaking), and fingerprint/
dimension/normalization compatibility checks.
"""

from __future__ import annotations

import numpy as np
import pytest

from clinsearch.data.embeddings.models import EmbeddingBatch, QueryEmbedding
from clinsearch.data.indexing.dense import FaissDenseIndex
from clinsearch.data.indexing.exceptions import (
    IncompatibleIndexError,
    IndexBuildError,
)


def _make_batch(
    n: int = 5,
    dim: int = 768,
    normalized: bool = True,
    embedding_fp: str = "a" * 16,
    chunk_ids: tuple[str, ...] | None = None,
    vectors: np.ndarray | None = None,
) -> EmbeddingBatch:
    if chunk_ids is None:
        chunk_ids = tuple(f"doc1__v_abc123__c{i:03d}" for i in range(n))
    if vectors is None:
        rng = np.random.default_rng(42)
        v = rng.standard_normal((n, dim)).astype(np.float32)
        if normalized:
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            v = (v / norms).astype(np.float32)
        vectors = v

    return EmbeddingBatch(
        chunk_ids=chunk_ids,
        vectors=vectors,
        model_id="ncbi/MedCPT-Article-Encoder",
        model_revision="d05a736da4bb84ee4057b7f7999485be6ed85465",
        config_fingerprint=embedding_fp,
        normalized=normalized,
        dimension=dim,
    )


def _make_query(
    dim: int = 768,
    embedding_fp: str = "a" * 16,
    normalized: bool = True,
    vector: np.ndarray | None = None,
) -> QueryEmbedding:
    if vector is None:
        rng = np.random.default_rng(123)
        vector = rng.standard_normal((dim,)).astype(np.float32)
        if normalized:
            vector = (vector / np.linalg.norm(vector)).astype(np.float32)

    return QueryEmbedding(
        query_text="clinical trial text",
        vector=vector,
        model_id="ncbi/MedCPT-Query-Encoder",
        model_revision="d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
        config_fingerprint=embedding_fp,
        normalized=normalized,
        dimension=dim,
    )


class TestFaissDenseIndexBuild:
    """Tests for FaissDenseIndex.build() validation."""

    def test_build_valid(self):
        batch = _make_batch(5)
        index = FaissDenseIndex.build(embedding_batch=batch)
        assert index.ntotal == 5
        assert index.dimension == 768
        assert index.chunk_ids == batch.chunk_ids
        assert index.embedding_fingerprint == "a" * 16

    def test_build_rejects_non_normalized(self):
        batch = _make_batch(3, normalized=False)
        with pytest.raises(IncompatibleIndexError, match="normalized"):
            FaissDenseIndex.build(embedding_batch=batch)

    def test_build_rejects_non_2d_vectors(self):
        batch = _make_batch(1)
        batch.__dict__["vectors"] = np.ones(768, dtype=np.float32)
        with pytest.raises(IndexBuildError, match="2D matrix"):
            FaissDenseIndex.build(embedding_batch=batch)

    def test_build_rejects_non_float32_dtype(self):
        batch = _make_batch(2)
        batch.__dict__["vectors"] = np.ones((2, 768), dtype=np.float64)
        with pytest.raises(IndexBuildError, match="float32"):
            FaissDenseIndex.build(embedding_batch=batch)

    def test_build_rejects_non_finite_values(self):
        batch = _make_batch(2)
        v = np.ones((2, 768), dtype=np.float32)
        v[0, 0] = np.nan
        batch.__dict__["vectors"] = v
        with pytest.raises(IndexBuildError, match="Non-finite"):
            FaissDenseIndex.build(embedding_batch=batch)

    def test_build_rejects_zero_norm_vectors(self):
        batch = _make_batch(2)
        batch.__dict__["vectors"] = np.zeros((2, 768), dtype=np.float32)
        with pytest.raises(IndexBuildError, match="Zero-norm"):
            FaissDenseIndex.build(embedding_batch=batch)

    def test_build_rejects_duplicate_chunk_ids(self):
        batch = _make_batch(2)
        batch.__dict__["chunk_ids"] = ("chunk_1", "chunk_1")
        with pytest.raises(IndexBuildError, match="Duplicate"):
            FaissDenseIndex.build(embedding_batch=batch)

    def test_build_empty(self):
        empty_cids: tuple[str, ...] = ()
        empty_vecs = np.zeros((0, 768), dtype=np.float32)
        batch = _make_batch(0, chunk_ids=empty_cids, vectors=empty_vecs)
        index = FaissDenseIndex.build(embedding_batch=batch)
        assert index.ntotal == 0
        assert index.chunk_ids == ()


class TestFaissDenseIndexSearch:
    """Tests for FaissDenseIndex.search() validation and behavior."""

    def test_search_valid(self):
        batch = _make_batch(5)
        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query()

        results = index.search(query=query, top_k=3)
        assert len(results) == 3
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert results[2].rank == 3
        assert all(r.score >= -1.0 and r.score <= 1.0 for r in results)

    def test_search_invalid_top_k_raises(self):
        batch = _make_batch(3)
        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query()

        with pytest.raises(ValueError, match="top_k must be >= 1"):
            index.search(query=query, top_k=0)

    def test_search_mismatched_fingerprint_raises(self):
        batch = _make_batch(3, embedding_fp="a" * 16)
        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query(embedding_fp="b" * 16)

        with pytest.raises(IncompatibleIndexError, match="fingerprint"):
            index.search(query=query, top_k=3)

    def test_search_unnormalized_query_raises(self):
        batch = _make_batch(3)
        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query(normalized=False)

        with pytest.raises(IncompatibleIndexError, match="normalized"):
            index.search(query=query, top_k=3)

    def test_search_mismatched_dimension_raises(self):
        batch = _make_batch(3, dim=768)
        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query(dim=512)

        with pytest.raises(IncompatibleIndexError, match="dimension"):
            index.search(query=query, top_k=3)

    def test_search_non_finite_query_raises(self):
        batch = _make_batch(3)
        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query()
        v = np.ones(768, dtype=np.float32)
        v[0] = np.nan
        query.__dict__["vector"] = v

        with pytest.raises(IncompatibleIndexError, match="Non-finite"):
            index.search(query=query, top_k=3)

    def test_search_empty_index_returns_empty(self):
        empty_cids: tuple[str, ...] = ()
        empty_vecs = np.zeros((0, 768), dtype=np.float32)
        batch = _make_batch(0, chunk_ids=empty_cids, vectors=empty_vecs)
        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query()

        results = index.search(query=query, top_k=5)
        assert results == ()

    def test_deterministic_tie_breaking(self):
        """Tied scores must be broken by chunk_id ascending."""
        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        vectors = np.tile(v, (3, 1))
        chunk_ids = ("chunk_c", "chunk_a", "chunk_b")
        batch = _make_batch(3, dim=4, chunk_ids=chunk_ids, vectors=vectors)

        index = FaissDenseIndex.build(embedding_batch=batch)
        query = _make_query(dim=4, vector=v)

        results = index.search(query=query, top_k=3)

        # All scores are 1.0, so tie-breaking sorts by chunk_id ascending
        assert results[0].chunk_id == "chunk_a"
        assert results[1].chunk_id == "chunk_b"
        assert results[2].chunk_id == "chunk_c"

    def test_search_known_nearest_neighbor(self):
        """Verify exact nearest neighbor for known vectors."""
        target = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        far = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        vectors = np.vstack([target, far])
        chunk_ids = ("nearest", "farthest")
        batch = _make_batch(2, dim=4, chunk_ids=chunk_ids, vectors=vectors)

        index = FaissDenseIndex.build(embedding_batch=batch)
        query_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        query = _make_query(dim=4, vector=query_vec)

        results = index.search(query=query, top_k=2)
        assert len(results) == 2
        assert results[0].chunk_id == "nearest"
        assert results[0].score == pytest.approx(1.0)
        assert results[1].chunk_id == "farthest"
        assert results[1].score == pytest.approx(0.0)
