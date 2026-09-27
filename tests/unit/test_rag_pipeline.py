"""Unit tests for RagPipeline orchestration, abstention, repair, and citation validation."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import numpy as np
import pytest

from clinsearch.data.embeddings.models import QueryEmbedding
from clinsearch.data.indexing.models import IndexManifest
from clinsearch.generation.exceptions import CitationValidationError, MalformedOutputError
from clinsearch.generation.mock_provider import MockGenerationProvider
from clinsearch.generation.models import GenerationConfig
from clinsearch.generation.pipeline import DEFAULT_ABSTENTION_TEXT, RagPipeline
from clinsearch.retrieval.models import RerankedCandidate, RetrievalResult
from clinsearch.retrieval.protocols import ChunkRecord
from clinsearch.retrieval.resolver import InMemoryChunkResolver


def _make_manifest() -> IndexManifest:
    return IndexManifest(
        index_id="index_test",
        algorithm_version="1.0.0",
        corpus_snapshot_id="snap1",
        corpus_snapshot_digest="digest1",
        chunking_fingerprint="chunk_fp",
        embedding_fingerprint="emb_fp",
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


def _make_query_embedding(text: str = "Is pembrolizumab effective?") -> QueryEmbedding:
    vec = np.zeros(768, dtype=np.float32)
    vec[0] = 1.0
    return QueryEmbedding(
        query_text=text,
        vector=vec,
        model_id="ncbi/MedCPT-Query-Encoder",
        model_revision="d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
        dimension=768,
        config_fingerprint="fp_query",
        normalized=True,
    )


def test_pipeline_empty_retrieval_deterministic_abstention() -> None:
    mock_retrieval = MagicMock()
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        candidates=(),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver()
    provider = MockGenerationProvider()
    pipeline = RagPipeline(mock_retrieval, resolver, provider)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    resp = pipeline.generate_answer(
        query_id="q1",
        query=query,
        dense_index=MagicMock(),
        lexical_index=MagicMock(),
        manifest=manifest,
    )

    assert resp.insufficient_evidence is True
    assert resp.abstention_type == "deterministic_pre_generation"
    assert resp.answer == DEFAULT_ABSTENTION_TEXT
    assert resp.claims == ()
    assert resp.citations == ()
    assert resp.evidence == ()
    assert resp.retrieval_provenance.candidates_retrieved == 0
    assert provider.call_count == 0


def test_pipeline_min_reranker_score_threshold_abstention() -> None:
    mock_retrieval = MagicMock()
    candidate = RerankedCandidate(
        chunk_id="c1",
        document_id="doc1",
        rerank_score=0.4,
        rerank_rank=1,
        fusion_score=0.015,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
    )
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        reranker_model_id="ncbi/MedCPT-Cross-Encoder",
        candidates=(candidate,),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver(
        {"c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="Text 1")}
    )
    provider = MockGenerationProvider()
    config = GenerationConfig(min_reranker_score=1.0)
    pipeline = RagPipeline(mock_retrieval, resolver, provider, config=config)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    resp = pipeline.generate_answer(
        query_id="q1",
        query=query,
        dense_index=MagicMock(),
        lexical_index=MagicMock(),
        manifest=manifest,
    )

    assert resp.insufficient_evidence is True
    assert resp.abstention_type == "deterministic_pre_generation"
    assert provider.call_count == 0


def test_pipeline_min_fusion_score_threshold_abstention() -> None:
    mock_retrieval = MagicMock()
    candidate = RerankedCandidate(
        chunk_id="c1",
        document_id="doc1",
        rerank_score=0.0,
        rerank_rank=1,
        fusion_score=0.01,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
    )
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        reranker_model_id=None,
        candidates=(candidate,),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver(
        {"c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="Text 1")}
    )
    provider = MockGenerationProvider()
    config = GenerationConfig(min_fusion_score=0.05)
    pipeline = RagPipeline(mock_retrieval, resolver, provider, config=config)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    resp = pipeline.generate_answer(
        query_id="q1",
        query=query,
        dense_index=MagicMock(),
        lexical_index=MagicMock(),
        manifest=manifest,
    )

    assert resp.insufficient_evidence is True
    assert resp.abstention_type == "deterministic_pre_generation"
    assert provider.call_count == 0


def test_pipeline_normal_generation_success() -> None:
    mock_retrieval = MagicMock()
    candidate = RerankedCandidate(
        chunk_id="c1",
        document_id="doc1",
        rerank_score=3.5,
        rerank_rank=1,
        fusion_score=0.03,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
    )
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        reranker_model_id="ncbi/MedCPT-Cross-Encoder",
        candidates=(candidate,),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver(
        {
            "c1": ChunkRecord(
                chunk_id="c1",
                document_id="doc1",
                text="Drug X is well tolerated in Phase 3 trials.",
            )
        }
    )
    json_resp = (
        '{"answer_text": "Drug X is well tolerated.", '
        '"claims": [{"claim_id": "C1", "text": "Drug X is well tolerated.", "citations": ["E1"]}], '
        '"citations_used": ["E1"], '
        '"insufficient_evidence": false}'
    )
    provider = MockGenerationProvider(responses=[json_resp])
    pipeline = RagPipeline(mock_retrieval, resolver, provider)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    resp = pipeline.generate_answer(
        query_id="q1",
        query=query,
        dense_index=MagicMock(),
        lexical_index=MagicMock(),
        manifest=manifest,
    )

    assert resp.insufficient_evidence is False
    assert resp.abstention_type == "none"
    assert resp.answer == "Drug X is well tolerated. [E1]"
    assert resp.citations == ("E1",)
    assert len(resp.claims) == 1
    assert resp.claims[0].claim_id == "C1"
    assert resp.validation_provenance.is_valid is True
    assert provider.call_count == 1
    assert resp.stage_latencies_ms.generation_latency_ms > 0


def test_pipeline_model_declared_abstention() -> None:
    mock_retrieval = MagicMock()
    candidate = RerankedCandidate(
        chunk_id="c1",
        document_id="doc1",
        rerank_score=2.0,
        rerank_rank=1,
        fusion_score=0.03,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
    )
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        candidates=(candidate,),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver(
        {"c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="Irrelevant context.")}
    )
    json_resp = (
        '{"answer_text": "The provided text does not contain efficacy data.", '
        '"claims": [], "citations_used": [], "insufficient_evidence": true}'
    )
    provider = MockGenerationProvider(responses=[json_resp])
    pipeline = RagPipeline(mock_retrieval, resolver, provider)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    resp = pipeline.generate_answer(
        query_id="q1",
        query=query,
        dense_index=MagicMock(),
        lexical_index=MagicMock(),
        manifest=manifest,
    )

    assert resp.insufficient_evidence is True
    assert resp.abstention_type == "model_declared"
    assert resp.answer == "The provided text does not contain efficacy data."
    assert resp.validation_provenance.is_valid is True


def test_pipeline_bounded_repair_success() -> None:
    mock_retrieval = MagicMock()
    candidate = RerankedCandidate(
        chunk_id="c1",
        document_id="doc1",
        rerank_score=3.0,
        rerank_rank=1,
        fusion_score=0.03,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
    )
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        candidates=(candidate,),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver(
        {"c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="Phase 3 results.")}
    )
    bad_resp = "This is not JSON at all."
    good_resp = (
        '{"answer_text": "Phase 3 results confirmed safety.", '
        '"claims": [{"claim_id": "C1", "text": "Phase 3 results confirmed safety.", '
        '"citations": ["E1"]}], '
        '"citations_used": ["E1"], '
        '"insufficient_evidence": false}'
    )
    provider = MockGenerationProvider(responses=[bad_resp, good_resp])
    pipeline = RagPipeline(mock_retrieval, resolver, provider)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    resp = pipeline.generate_answer(
        query_id="q1",
        query=query,
        dense_index=MagicMock(),
        lexical_index=MagicMock(),
        manifest=manifest,
    )

    assert provider.call_count == 2
    assert resp.insufficient_evidence is False
    assert resp.answer == "Phase 3 results confirmed safety. [E1]"


def test_pipeline_bounded_repair_failure_raises() -> None:
    mock_retrieval = MagicMock()
    candidate = RerankedCandidate(
        chunk_id="c1",
        document_id="doc1",
        rerank_score=3.0,
        rerank_rank=1,
        fusion_score=0.03,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
    )
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        candidates=(candidate,),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver(
        {"c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="Phase 3 results.")}
    )
    provider = MockGenerationProvider(responses=["MALFORMED 1", "MALFORMED 2"])
    pipeline = RagPipeline(mock_retrieval, resolver, provider)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    with pytest.raises(MalformedOutputError):
        pipeline.generate_answer(
            query_id="q1",
            query=query,
            dense_index=MagicMock(),
            lexical_index=MagicMock(),
            manifest=manifest,
        )
    assert provider.call_count == 2


def test_pipeline_citation_validation_failure_raises() -> None:
    mock_retrieval = MagicMock()
    candidate = RerankedCandidate(
        chunk_id="c1",
        document_id="doc1",
        rerank_score=3.0,
        rerank_rank=1,
        fusion_score=0.03,
        fusion_rank=1,
        in_dense=True,
        in_lexical=True,
    )
    mock_retrieval.retrieve.return_value = RetrievalResult(
        query_id="q1",
        query_text="Is drug X safe?",
        query_config_fingerprint="fp1",
        index_id="index_test",
        fusion_strategy="hybrid_rrf",
        candidates=(candidate,),
        created_at=datetime.now(UTC),
    )
    resolver = InMemoryChunkResolver(
        {"c1": ChunkRecord(chunk_id="c1", document_id="doc1", text="Phase 3 results.")}
    )
    # Cites non-existent E99
    bad_citation_resp = (
        '{"answer_text": "Phase 3 results confirmed safety.", '
        '"claims": [{"claim_id": "C1", "text": "Phase 3 results confirmed safety.", '
        '"citations": ["E99"]}], '
        '"citations_used": ["E99"], '
        '"insufficient_evidence": false}'
    )
    provider = MockGenerationProvider(responses=[bad_citation_resp])
    pipeline = RagPipeline(mock_retrieval, resolver, provider)

    manifest = _make_manifest()
    query = _make_query_embedding("Is drug X safe?")
    with pytest.raises(CitationValidationError) as exc_info:
        pipeline.generate_answer(
            query_id="q1",
            query=query,
            dense_index=MagicMock(),
            lexical_index=MagicMock(),
            manifest=manifest,
        )
    assert "E99" in str(exc_info.value)
