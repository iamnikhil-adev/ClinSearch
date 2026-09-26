"""Unit tests for RetrievalPipeline orchestration."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import numpy as np
import pytest

from clinsearch.data.embeddings.models import QueryEmbedding
from clinsearch.data.indexing.models import (
    DenseCandidate,
    IndexManifest,
    LexicalCandidate,
)
from clinsearch.reranking.protocols import RerankerProtocol
from clinsearch.retrieval.exceptions import IncompatibleQueryError
from clinsearch.retrieval.models import (
    FusedCandidate,
    FusionStrategy,
    RerankedCandidate,
    RetrievalConfig,
    RetrievalResult,
)
from clinsearch.retrieval.pipeline import RetrievalPipeline
from clinsearch.retrieval.protocols import ChunkRecord
from clinsearch.retrieval.resolver import InMemoryChunkResolver


def _make_manifest(fingerprint: str = "fp_abc123") -> IndexManifest:
    return IndexManifest(
        index_id="index_test",
        algorithm_version="1.0.0",
        corpus_snapshot_id="snapshot_1",
        corpus_snapshot_digest="snap_digest",
        chunking_fingerprint="chunk_fp",
        embedding_fingerprint=fingerprint,
        embedding_dimension=768,
        total_indexed_chunks=10,
        dense_index_type="IndexFlatIP",
        similarity_metric="inner_product",
        lexical_tokenizer_version="1.0.0",
        bm25_k1=1.5,
        bm25_b=0.75,
        index_config_fingerprint="cfg_fp",
        created_at=datetime.now(UTC),
    )


def _make_query_embedding(
    fingerprint: str = "fp_abc123", text: str = "test query"
) -> QueryEmbedding:
    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0  # L2 norm = 1.0
    return QueryEmbedding(
        query_text=text,
        vector=vec,
        model_id="ncbi/MedCPT-Query-Encoder",
        model_revision="d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
        config_fingerprint=fingerprint,
        normalized=True,
    )


def test_pipeline_invalid_arguments() -> None:
    service = MagicMock()
    resolver = InMemoryChunkResolver()
    pipeline = RetrievalPipeline(index_service=service, resolver=resolver)

    dense_index = MagicMock()
    lexical_index = MagicMock()
    manifest = _make_manifest()
    query = _make_query_embedding()

    with pytest.raises(ValueError, match="query_id must be a non-empty string"):
        pipeline.retrieve("", query, dense_index, lexical_index, manifest)

    with pytest.raises(ValueError, match="query_id must be a non-empty string"):
        pipeline.retrieve("   ", query, dense_index, lexical_index, manifest)

    with pytest.raises(ValueError, match="top_k must be >= 1"):
        pipeline.retrieve("q1", query, dense_index, lexical_index, manifest, top_k=0)


def test_pipeline_incompatible_query_fingerprint() -> None:
    service = MagicMock()
    resolver = InMemoryChunkResolver()
    pipeline = RetrievalPipeline(index_service=service, resolver=resolver)

    dense_index = MagicMock()
    lexical_index = MagicMock()
    manifest = _make_manifest(fingerprint="manifest_fp")
    query = _make_query_embedding(fingerprint="different_fp")

    with pytest.raises(IncompatibleQueryError, match="does not match index embedding fingerprint"):
        pipeline.retrieve("q1", query, dense_index, lexical_index, manifest)


def test_pipeline_empty_search_results() -> None:
    service = MagicMock()
    resolver = InMemoryChunkResolver()
    pipeline = RetrievalPipeline(index_service=service, resolver=resolver)

    dense_index = MagicMock()
    dense_index.search.return_value = ()
    lexical_index = MagicMock()
    lexical_index.search.return_value = ()
    manifest = _make_manifest()
    query = _make_query_embedding()

    result = pipeline.retrieve("q_empty", query, dense_index, lexical_index, manifest)

    assert result.query_id == "q_empty"
    assert result.query_text == "test query"
    assert result.index_id == "index_test"
    assert result.candidates == ()
    assert "dense_latency_ms" in result.stage_latencies_ms
    assert "lexical_latency_ms" in result.stage_latencies_ms
    assert "total_latency_ms" in result.stage_latencies_ms


def test_pipeline_hybrid_rrf_no_reranker() -> None:
    records = {
        "c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="chunk 1 text"),
        "c2": ChunkRecord(chunk_id="c2", document_id="doc2", text="chunk 2 text"),
    }
    resolver = InMemoryChunkResolver(records)
    service = MagicMock()

    dense_index = MagicMock()
    dense_index.search.return_value = (DenseCandidate(chunk_id="c1", score=0.95, rank=1),)
    lexical_index = MagicMock()
    lexical_index.search.return_value = (
        LexicalCandidate(chunk_id="c2", score=12.0, rank=1),
        LexicalCandidate(chunk_id="c1", score=8.0, rank=2),
    )

    manifest = _make_manifest()
    query = _make_query_embedding()
    config = RetrievalConfig(
        fusion_strategy=FusionStrategy.HYBRID_RRF,
        use_reranker=False,
        final_top_k=5,
    )
    pipeline = RetrievalPipeline(index_service=service, resolver=resolver, config=config)

    result = pipeline.retrieve("q1", query, dense_index, lexical_index, manifest)

    assert result.query_id == "q1"
    assert len(result.candidates) == 2
    assert all(isinstance(c, FusedCandidate) for c in result.candidates)
    # c1 is in both dense (rank 1) and lexical (rank 2)
    # RRF score for c1 = 1/(60+1) + 1/(60+2) = 1/61 + 1/62 ≈ 0.01639 + 0.01613 = 0.03252
    # c2 is only in lexical (rank 1) -> 1/61 ≈ 0.01639
    assert result.candidates[0].chunk_id == "c1"
    assert result.candidates[0].document_id == "doc1"
    assert result.candidates[0].fusion_rank == 1
    assert result.candidates[1].chunk_id == "c2"
    assert result.candidates[1].document_id == "doc2"
    assert result.candidates[1].fusion_rank == 2

    assert result.reranker_model_id is None


def test_pipeline_ablation_dense_only() -> None:
    records = {
        "c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="text 1"),
        "c2": ChunkRecord(chunk_id="c2", document_id="doc2", text="text 2"),
    }
    resolver = InMemoryChunkResolver(records)
    service = MagicMock()

    dense_index = MagicMock()
    dense_index.search.return_value = (
        DenseCandidate(chunk_id="c2", score=0.9, rank=1),
        DenseCandidate(chunk_id="c1", score=0.8, rank=2),
    )
    lexical_index = MagicMock()
    lexical_index.search.return_value = (LexicalCandidate(chunk_id="c1", score=15.0, rank=1),)

    manifest = _make_manifest()
    query = _make_query_embedding()
    config = RetrievalConfig(
        fusion_strategy=FusionStrategy.DENSE_ONLY,
        use_reranker=False,
    )
    pipeline = RetrievalPipeline(index_service=service, resolver=resolver, config=config)
    result = pipeline.retrieve("q_dense", query, dense_index, lexical_index, manifest)

    assert len(result.candidates) == 2
    assert result.candidates[0].chunk_id == "c2"
    assert result.candidates[0].fusion_score == 1.0  # 1.0 / 1
    assert result.candidates[1].chunk_id == "c1"
    assert result.candidates[1].fusion_score == 0.5  # 1.0 / 2


def test_pipeline_ablation_lexical_only() -> None:
    records = {
        "c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="text 1"),
        "c2": ChunkRecord(chunk_id="c2", document_id="doc2", text="text 2"),
    }
    resolver = InMemoryChunkResolver(records)
    service = MagicMock()

    dense_index = MagicMock()
    dense_index.search.return_value = (DenseCandidate(chunk_id="c2", score=0.9, rank=1),)
    lexical_index = MagicMock()
    lexical_index.search.return_value = (
        LexicalCandidate(chunk_id="c1", score=15.0, rank=1),
        LexicalCandidate(chunk_id="c2", score=10.0, rank=2),
    )

    manifest = _make_manifest()
    query = _make_query_embedding()
    config = RetrievalConfig(
        fusion_strategy=FusionStrategy.LEXICAL_ONLY,
        use_reranker=False,
    )
    pipeline = RetrievalPipeline(index_service=service, resolver=resolver, config=config)
    result = pipeline.retrieve("q_lex", query, dense_index, lexical_index, manifest)

    assert len(result.candidates) == 2
    assert result.candidates[0].chunk_id == "c1"
    assert result.candidates[0].fusion_score == 1.0
    assert result.candidates[1].chunk_id == "c2"
    assert result.candidates[1].fusion_score == 0.5


def test_pipeline_with_reranker() -> None:
    records = {
        "c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="text 1"),
        "c2": ChunkRecord(chunk_id="c2", document_id="doc2", text="text 2"),
    }
    resolver = InMemoryChunkResolver(records)
    service = MagicMock()

    dense_index = MagicMock()
    dense_index.search.return_value = (DenseCandidate(chunk_id="c1", score=0.9, rank=1),)
    lexical_index = MagicMock()
    lexical_index.search.return_value = (LexicalCandidate(chunk_id="c2", score=12.0, rank=1),)

    mock_reranker = MagicMock(spec=RerankerProtocol)
    mock_reranker.model_id = "ncbi/MedCPT-Cross-Encoder"
    mock_reranker.model_revision = "71caf65d4927987813984f54c284405a13fcca49"
    mock_reranker.config_fingerprint = "reranker_fp_123"

    # Reranker returns c2 first despite c1 having higher fusion rank
    mock_reranker.rerank.return_value = (
        RerankedCandidate(
            chunk_id="c2",
            document_id="doc2",
            rerank_score=4.5,
            rerank_rank=1,
            fusion_score=0.01639,
            fusion_rank=2,
            in_dense=False,
            in_lexical=True,
            dense_score=None,
            dense_rank=None,
            lexical_score=12.0,
            lexical_rank=1,
        ),
        RerankedCandidate(
            chunk_id="c1",
            document_id="doc1",
            rerank_score=1.2,
            rerank_rank=2,
            fusion_score=0.01639,
            fusion_rank=1,
            in_dense=True,
            in_lexical=False,
            dense_score=0.9,
            dense_rank=1,
            lexical_score=None,
            lexical_rank=None,
        ),
    )

    manifest = _make_manifest()
    query = _make_query_embedding()
    config = RetrievalConfig(
        fusion_strategy=FusionStrategy.HYBRID_RRF,
        use_reranker=True,
        final_top_k=2,
    )
    pipeline = RetrievalPipeline(
        index_service=service,
        resolver=resolver,
        config=config,
        reranker=mock_reranker,
    )

    result = pipeline.retrieve("q_rerank", query, dense_index, lexical_index, manifest)

    assert result.reranker_model_id == "ncbi/MedCPT-Cross-Encoder"
    assert result.reranker_model_revision == "71caf65d4927987813984f54c284405a13fcca49"
    assert result.reranker_config_fingerprint == "reranker_fp_123"
    assert len(result.candidates) == 2
    assert isinstance(result.candidates[0], RerankedCandidate)
    assert result.candidates[0].chunk_id == "c2"
    assert result.candidates[0].rerank_rank == 1
    assert result.stage_latencies_ms["rerank_latency_ms"] >= 0.0

    # Ensure reranker was called with resolved texts
    mock_reranker.rerank.assert_called_once()
    _, kwargs = mock_reranker.rerank.call_args
    assert kwargs["chunk_texts"] == {"c1": "text 1", "c2": "text 2"}


def test_retrieval_config_validation_and_fingerprint() -> None:
    cfg = RetrievalConfig(
        dense_top_k=20,
        lexical_top_k=20,
        fusion_top_k=30,
        rerank_top_k=20,
        final_top_k=10,
    )
    assert len(cfg.fingerprint) == 16

    # final_top_k > fusion_top_k
    with pytest.raises(ValueError, match="cannot exceed fusion_top_k"):
        RetrievalConfig(final_top_k=50, fusion_top_k=40)

    # final_top_k > rerank_top_k when use_reranker=True
    with pytest.raises(ValueError, match="cannot exceed rerank_top_k"):
        RetrievalConfig(final_top_k=30, rerank_top_k=20, use_reranker=True)


def test_retrieval_pipeline_config_property() -> None:
    service = MagicMock()
    resolver = InMemoryChunkResolver()
    cfg = RetrievalConfig(final_top_k=7)
    pipeline = RetrievalPipeline(index_service=service, resolver=resolver, config=cfg)
    assert pipeline.config.final_top_k == 7


def test_retrieval_result_candidate_coercion() -> None:
    res_none = RetrievalResult(
        query_id="q1",
        query_text="text",
        query_config_fingerprint="fp",
        index_id="idx",
        fusion_strategy="HYBRID_RRF",
        candidates=None,  # type: ignore[arg-type]
        created_at=datetime.now(UTC),
    )
    assert res_none.candidates == ()

    cand = FusedCandidate(
        chunk_id="c1",
        document_id="d1",
        fusion_score=1.0,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
        dense_score=1.0,
        dense_rank=1,
        lexical_score=1.0,
        lexical_rank=1,
    )
    res_single = RetrievalResult(
        query_id="q1",
        query_text="text",
        query_config_fingerprint="fp",
        index_id="idx",
        fusion_strategy="HYBRID_RRF",
        candidates=cand,  # type: ignore[arg-type]
        created_at=datetime.now(UTC),
    )
    assert res_single.candidates == (cand,)
