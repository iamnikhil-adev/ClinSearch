"""Unit tests for EmbeddingService."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from clinsearch.data.chunking.models import ChunkMetadata, DocumentChunk, SourceSpan
from clinsearch.data.embeddings.exceptions import DuplicateChunkIdError
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig, QueryEmbedding
from clinsearch.data.embeddings.service import EmbeddingService


class FakeEmbeddingProvider:
    """In-memory mock embedding provider for testing EmbeddingService orchestration."""

    def __init__(self) -> None:
        self.chunk_calls: list[tuple[Sequence[DocumentChunk], EmbeddingConfig]] = []
        self.query_calls: list[tuple[str, EmbeddingConfig]] = []

    def embed_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        config: EmbeddingConfig,
    ) -> EmbeddingBatch:
        self.chunk_calls.append((chunks, config))
        n = len(chunks)
        vecs = np.zeros((n, 768), dtype=np.float32)
        if n > 0:
            vecs[:, 0] = 1.0  # Normalized unit vector along dim 0
        return EmbeddingBatch(
            chunk_ids=tuple(c.chunk_id for c in chunks),
            vectors=vecs,
            dimension=768,
            model_id=config.document_model_id,
            model_revision=config.document_model_revision,
            config_fingerprint=config.fingerprint,
            normalized=config.normalize_embeddings,
            batch_size=config.batch_size,
            device=config.device,
        )

    def embed_query(
        self,
        query: str,
        config: EmbeddingConfig,
    ) -> QueryEmbedding:
        self.query_calls.append((query, config))
        vec = np.zeros(768, dtype=np.float32)
        vec[0] = 1.0
        return QueryEmbedding(
            query_text=query,
            vector=vec,
            dimension=768,
            model_id=config.query_model_id,
            model_revision=config.query_model_revision,
            config_fingerprint=config.fingerprint,
            normalized=config.normalize_embeddings,
            device=config.device,
        )


def _make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc_123",
        chunk_index=0,
        text=text,
        metadata=ChunkMetadata(
            source_spans=(
                SourceSpan(
                    source_type="abstract",
                    section_index=0,
                    start_char=0,
                    end_char=len(text),
                ),
            ),
            section_labels=("BACKGROUND",),
            is_title_chunk=False,
        ),
        character_count=len(text),
        word_count=len(text.split()),
        estimated_token_count=max(1, (len(text) + 2) // 4),
        chunker_version="v1.0.0_abcdef1234567890",
    )


def test_embedding_service_initialization_defaults() -> None:
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider=provider)

    assert service.provider is provider
    assert isinstance(service.config, EmbeddingConfig)
    assert service.config.algorithm_version == "1.0.0"


def test_embedding_service_embed_chunks_empty() -> None:
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider=provider)

    batch = service.embed_chunks([])

    assert len(batch) == 0
    assert batch.vectors.shape == (0, 768)
    assert batch.chunk_ids == ()
    assert len(provider.chunk_calls) == 0  # Service returns early without hitting provider


def test_embedding_service_embed_chunks_order_preservation() -> None:
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider=provider)

    chunks = [
        _make_chunk("doc_123__v_1234__c000", "First chunk text."),
        _make_chunk("doc_123__v_1234__c001", "Second chunk text."),
        _make_chunk("doc_123__v_1234__c002", "Third chunk text."),
    ]

    batch = service.embed_chunks(chunks)

    assert len(batch) == 3
    assert batch.chunk_ids == (
        "doc_123__v_1234__c000",
        "doc_123__v_1234__c001",
        "doc_123__v_1234__c002",
    )
    assert len(provider.chunk_calls) == 1
    passed_chunks, _ = provider.chunk_calls[0]
    assert [c.chunk_id for c in passed_chunks] == [
        "doc_123__v_1234__c000",
        "doc_123__v_1234__c001",
        "doc_123__v_1234__c002",
    ]


def test_embedding_service_rejects_duplicate_chunk_ids() -> None:
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider=provider)

    chunks = [
        _make_chunk("doc_123__v_1234__c000", "First chunk text."),
        _make_chunk("doc_123__v_1234__c001", "Second chunk text."),
        _make_chunk("doc_123__v_1234__c000", "Duplicate chunk ID."),
    ]

    with pytest.raises(DuplicateChunkIdError) as exc_info:
        service.embed_chunks(chunks)

    assert "Duplicate chunk_id rejected" in str(exc_info.value)
    assert "doc_123__v_1234__c000" in str(exc_info.value)
    assert len(provider.chunk_calls) == 0  # Rejected before hitting provider


def test_embedding_service_embed_query_success() -> None:
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider=provider)

    query_embed = service.embed_query("  hypertension therapy efficacy  ")

    assert query_embed.query_text == "hypertension therapy efficacy"  # Stripped
    assert query_embed.dimension == 768
    assert len(provider.query_calls) == 1
    assert provider.query_calls[0][0] == "hypertension therapy efficacy"


@pytest.mark.parametrize("invalid_query", ["", "   ", "\t\n"])
def test_embedding_service_embed_query_rejects_empty(invalid_query: str) -> None:
    provider = FakeEmbeddingProvider()
    service = EmbeddingService(provider=provider)

    with pytest.raises(ValueError, match="cannot be empty or whitespace-only"):
        service.embed_query(invalid_query)

    assert len(provider.query_calls) == 0
