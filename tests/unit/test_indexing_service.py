"""Unit tests for HybridIndexService.

Tests build, search, save, load, normalization invariant checking,
snapshot provenance validation, fingerprint compatibility checking, and chunk/embedding alignment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clinsearch.data.chunking.models import ChunkMetadata, DocumentChunk
from clinsearch.data.embeddings.models import EmbeddingBatch, QueryEmbedding
from clinsearch.data.indexing.exceptions import (
    IncompatibleIndexError,
    IndexBuildError,
)
from clinsearch.data.indexing.models import IndexConfig
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.service import HybridIndexService


def _make_chunks_and_embeddings(
    n: int = 5,
    dim: int = 768,
    normalized: bool = True,
    doc_id: str = "10.1000/182",
    chunking_fp: str = "b" * 16,
    embedding_fp: str = "a" * 16,
) -> tuple[tuple[DocumentChunk, ...], EmbeddingBatch]:
    chunks = []
    chunk_ids = []
    for i in range(n):
        cid = f"{doc_id}__v_{chunking_fp}__c{i:03d}"
        chunk_ids.append(cid)
        c = DocumentChunk(
            chunk_id=cid,
            document_id=doc_id,
            chunk_index=i,
            text=f"Biomedical clinical trial chunk text content {i}.",
            character_count=50,
            word_count=7,
            estimated_token_count=13,
            chunker_version="v1.0.0_b" + "0" * 15,
            metadata=ChunkMetadata(
                section_labels=("Methods",),
            ),
        )
        chunks.append(c)

    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    if normalized:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = (vectors / norms).astype(np.float32)

    batch = EmbeddingBatch(
        chunk_ids=tuple(chunk_ids),
        vectors=vectors,
        model_id="ncbi/MedCPT-Article-Encoder",
        model_revision="d05a736da4bb84ee4057b7f7999485be6ed85465",
        config_fingerprint=embedding_fp,
        normalized=normalized,
        dimension=dim,
    )

    return tuple(chunks), batch


def _make_query_embedding(
    dim: int = 768,
    embedding_fp: str = "a" * 16,
    normalized: bool = True,
) -> QueryEmbedding:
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


class TestHybridIndexService:
    """Tests for HybridIndexService build, save, load, search."""

    def test_build_and_search_success(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        service = HybridIndexService(repository=repo)
        chunks, batch = _make_chunks_and_embeddings()

        config = IndexConfig()
        corpus_id = "00000000-0000-0000-0000-000000000001"
        corpus_digest = "c" * 64
        chunking_fp = "b" * 16

        dense, lexical, manifest = service.build(
            chunks=chunks,
            embedding_batch=batch,
            index_config=config,
            corpus_snapshot_id=corpus_id,
            corpus_snapshot_digest=corpus_digest,
            chunking_fingerprint=chunking_fp,
        )

        assert manifest.total_indexed_chunks == 5
        assert dense.ntotal == 5
        assert lexical.total_chunks == 5

        query_emb = _make_query_embedding()

        dense_res, lexical_res = service.search(
            dense_index=dense,
            lexical_index=lexical,
            manifest=manifest,
            query=query_emb,
            top_k=3,
        )

        assert len(dense_res) == 3
        assert len(lexical_res) <= 3
        assert all(r.score >= -1.0 and r.score <= 1.0 for r in dense_res)

    def test_build_rejects_empty_snapshot_provenance(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        service = HybridIndexService(repository=repo)
        chunks, batch = _make_chunks_and_embeddings()
        config = IndexConfig()

        with pytest.raises(IndexBuildError, match="corpus_snapshot_id"):
            service.build(
                chunks=chunks,
                embedding_batch=batch,
                index_config=config,
                corpus_snapshot_id="",
                corpus_snapshot_digest="c" * 64,
                chunking_fingerprint="b" * 16,
            )

        with pytest.raises(IndexBuildError, match="corpus_snapshot_digest"):
            service.build(
                chunks=chunks,
                embedding_batch=batch,
                index_config=config,
                corpus_snapshot_id="00000000-0000-0000-0000-000000000001",
                corpus_snapshot_digest="   ",
                chunking_fingerprint="b" * 16,
            )

    def test_build_rejects_non_normalized_batch(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        service = HybridIndexService(repository=repo)
        chunks, batch = _make_chunks_and_embeddings(normalized=False)

        config = IndexConfig()

        with pytest.raises(IncompatibleIndexError, match="normalized"):
            service.build(
                chunks=chunks,
                embedding_batch=batch,
                index_config=config,
                corpus_snapshot_id="00000000-0000-0000-0000-000000000001",
                corpus_snapshot_digest="c" * 64,
                chunking_fingerprint="b" * 16,
            )

    def test_build_rejects_mismatched_chunk_ids(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        service = HybridIndexService(repository=repo)
        chunks, batch = _make_chunks_and_embeddings()

        reversed_chunks = tuple(reversed(chunks))
        config = IndexConfig()

        with pytest.raises(IndexBuildError, match="do not match"):
            service.build(
                chunks=reversed_chunks,
                embedding_batch=batch,
                index_config=config,
                corpus_snapshot_id="00000000-0000-0000-0000-000000000001",
                corpus_snapshot_digest="c" * 64,
                chunking_fingerprint="b" * 16,
            )

    def test_save_and_load_index(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        service = HybridIndexService(repository=repo)
        chunks, batch = _make_chunks_and_embeddings()

        config = IndexConfig()
        dense, lexical, manifest = service.build(
            chunks=chunks,
            embedding_batch=batch,
            index_config=config,
            corpus_snapshot_id="00000000-0000-0000-0000-000000000001",
            corpus_snapshot_digest="c" * 64,
            chunking_fingerprint="b" * 16,
        )

        service.save(dense_index=dense, lexical_index=lexical, manifest=manifest)

        loaded_dense, loaded_lexical, loaded_manifest = service.load(manifest.index_id)

        assert loaded_manifest.index_id == manifest.index_id
        assert loaded_dense.ntotal == dense.ntotal
        assert loaded_lexical.total_chunks == lexical.total_chunks

    def test_search_validates_fingerprint_compatibility(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        service = HybridIndexService(repository=repo)
        chunks, batch = _make_chunks_and_embeddings()

        config = IndexConfig()
        dense, lexical, manifest = service.build(
            chunks=chunks,
            embedding_batch=batch,
            index_config=config,
            corpus_snapshot_id="00000000-0000-0000-0000-000000000001",
            corpus_snapshot_digest="c" * 64,
            chunking_fingerprint="b" * 16,
        )

        query_emb_mismatched_fp = _make_query_embedding(embedding_fp="wrong_fp_123456")

        with pytest.raises(IncompatibleIndexError, match="fingerprint"):
            service.search(
                dense_index=dense,
                lexical_index=lexical,
                manifest=manifest,
                query=query_emb_mismatched_fp,
                top_k=3,
            )
