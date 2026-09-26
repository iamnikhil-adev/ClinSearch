"""Unit tests for candidate unification, deduplication, and score fusion."""

from __future__ import annotations

import pytest

from clinsearch.data.indexing.models import DenseCandidate, LexicalCandidate
from clinsearch.retrieval.fusion import fuse_candidates, unify_candidates
from clinsearch.retrieval.models import FusionStrategy, UnifiedCandidate
from clinsearch.retrieval.protocols import ChunkRecord
from clinsearch.retrieval.resolver import InMemoryChunkResolver


def _make_resolver(chunk_ids: list[str]) -> InMemoryChunkResolver:
    records = {
        cid: ChunkRecord(chunk_id=cid, document_id=f"doc_{cid}", text=f"Text for {cid}")
        for cid in chunk_ids
    }
    return InMemoryChunkResolver(records)


class TestCandidateUnification:
    """Tests for candidate unification and deduplication."""

    def test_unify_candidates_deduplication(self):
        dense = [
            DenseCandidate(chunk_id="chunk_1", score=0.9, rank=1),
            DenseCandidate(chunk_id="chunk_2", score=0.8, rank=2),
        ]
        lexical = [
            LexicalCandidate(chunk_id="chunk_2", score=5.0, rank=1),
            LexicalCandidate(chunk_id="chunk_3", score=4.0, rank=2),
        ]
        resolver = _make_resolver(["chunk_1", "chunk_2", "chunk_3"])

        unified = unify_candidates(dense, lexical, resolver)
        assert len(unified) == 3

        by_id = {c.chunk_id: c for c in unified}

        # chunk_1: dense only
        assert by_id["chunk_1"].in_dense is True
        assert by_id["chunk_1"].in_lexical is False
        assert by_id["chunk_1"].dense_rank == 1
        assert by_id["chunk_1"].dense_score == 0.9
        assert by_id["chunk_1"].lexical_rank is None
        assert by_id["chunk_1"].document_id == "doc_chunk_1"

        # chunk_2: in both modalities
        assert by_id["chunk_2"].in_dense is True
        assert by_id["chunk_2"].in_lexical is True
        assert by_id["chunk_2"].dense_rank == 2
        assert by_id["chunk_2"].lexical_rank == 1
        assert by_id["chunk_2"].dense_score == 0.8
        assert by_id["chunk_2"].lexical_score == 5.0

        # chunk_3: lexical only
        assert by_id["chunk_3"].in_dense is False
        assert by_id["chunk_3"].in_lexical is True
        assert by_id["chunk_3"].dense_rank is None
        assert by_id["chunk_3"].lexical_rank == 2

    def test_unify_empty_returns_empty(self):
        resolver = InMemoryChunkResolver({})
        assert unify_candidates([], [], resolver) == ()


class TestCandidateFusion:
    """Tests for candidate fusion algorithms."""

    def test_hybrid_rrf_hand_calculated(self):
        # A: dense=1, lexical=2
        # B: dense=2, lexical=1
        # C: dense=3, lexical=None
        # With k=60:
        # Score A = 1/61 + 1/62 = 0.01639344 + 0.01612903 = 0.03252247
        # Score B = 1/62 + 1/61 = 0.03252247
        # Score C = 1/63 + 0    = 0.01587301
        # Since A and B are tied, chunk_id tie-breaker applies: "c_a" < "c_b"
        unified = (
            UnifiedCandidate(
                chunk_id="c_b",
                document_id="doc_b",
                dense_rank=2,
                lexical_rank=1,
                in_dense=True,
                in_lexical=True,
            ),
            UnifiedCandidate(
                chunk_id="c_a",
                document_id="doc_a",
                dense_rank=1,
                lexical_rank=2,
                in_dense=True,
                in_lexical=True,
            ),
            UnifiedCandidate(
                chunk_id="c_c",
                document_id="doc_c",
                dense_rank=3,
                in_dense=True,
                in_lexical=False,
            ),
        )

        fused = fuse_candidates(unified, strategy=FusionStrategy.HYBRID_RRF, rrf_k=60, top_k=3)
        assert len(fused) == 3

        expected_ab = 1.0 / 61.0 + 1.0 / 62.0
        expected_c = 1.0 / 63.0

        assert fused[0].chunk_id == "c_a"
        assert fused[0].fusion_rank == 1
        assert fused[0].fusion_score == pytest.approx(expected_ab)
        assert fused[0].document_id == "doc_a"

        assert fused[1].chunk_id == "c_b"
        assert fused[1].fusion_rank == 2
        assert fused[1].fusion_score == pytest.approx(expected_ab)
        assert fused[1].document_id == "doc_b"

        assert fused[2].chunk_id == "c_c"
        assert fused[2].fusion_rank == 3
        assert fused[2].fusion_score == pytest.approx(expected_c)
        assert fused[2].document_id == "doc_c"

    def test_dense_only_fusion(self):
        unified = (
            UnifiedCandidate(
                chunk_id="c_1",
                document_id="doc_1",
                dense_rank=2,
                in_dense=True,
                in_lexical=False,
            ),
            UnifiedCandidate(
                chunk_id="c_2",
                document_id="doc_2",
                dense_rank=1,
                in_dense=True,
                in_lexical=True,
            ),
            UnifiedCandidate(
                chunk_id="c_lex_only",
                document_id="doc_3",
                lexical_rank=1,
                in_dense=False,
                in_lexical=True,
            ),
        )

        fused = fuse_candidates(unified, strategy=FusionStrategy.DENSE_ONLY, top_k=5)
        # c_lex_only must be excluded
        assert len(fused) == 2
        assert fused[0].chunk_id == "c_2"
        assert fused[0].fusion_rank == 1
        assert fused[0].fusion_score == pytest.approx(1.0 / 1.0)
        assert fused[0].document_id == "doc_2"

        assert fused[1].chunk_id == "c_1"
        assert fused[1].fusion_rank == 2
        assert fused[1].fusion_score == pytest.approx(1.0 / 2.0)
        assert fused[1].document_id == "doc_1"

    def test_lexical_only_fusion(self):
        unified = (
            UnifiedCandidate(
                chunk_id="c_dense_only",
                document_id="doc_0",
                dense_rank=1,
                in_dense=True,
                in_lexical=False,
            ),
            UnifiedCandidate(
                chunk_id="c_2",
                document_id="doc_2",
                lexical_rank=2,
                in_dense=True,
                in_lexical=True,
            ),
            UnifiedCandidate(
                chunk_id="c_1",
                document_id="doc_1",
                lexical_rank=1,
                in_dense=False,
                in_lexical=True,
            ),
        )

        fused = fuse_candidates(unified, strategy=FusionStrategy.LEXICAL_ONLY, top_k=5)
        # c_dense_only must be excluded
        assert len(fused) == 2
        assert fused[0].chunk_id == "c_1"
        assert fused[0].fusion_rank == 1
        assert fused[0].fusion_score == pytest.approx(1.0 / 1.0)
        assert fused[0].document_id == "doc_1"

        assert fused[1].chunk_id == "c_2"
        assert fused[1].fusion_rank == 2
        assert fused[1].fusion_score == pytest.approx(1.0 / 2.0)
        assert fused[1].document_id == "doc_2"

    def test_top_k_truncation(self):
        candidates = tuple(
            UnifiedCandidate(
                chunk_id=f"c_{i}",
                document_id=f"d_{i}",
                dense_rank=i + 1,
                in_dense=True,
            )
            for i in range(10)
        )
        fused = fuse_candidates(candidates, strategy=FusionStrategy.DENSE_ONLY, top_k=3)
        assert len(fused) == 3
        assert [c.fusion_rank for c in fused] == [1, 2, 3]

    def test_empty_candidates_returns_empty(self):
        assert fuse_candidates([], strategy=FusionStrategy.HYBRID_RRF) == ()
