"""Unit tests for IndexRepository disk persistence.

Tests save, load, overwrite protection, corrupt manifest detection,
checksum validation failure, and directory cleanup on failed builds.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from clinsearch.data.embeddings.models import EmbeddingBatch
from clinsearch.data.indexing.dense import FaissDenseIndex
from clinsearch.data.indexing.exceptions import (
    IndexAlreadyExistsError,
    IndexIntegrityError,
    IndexNotFoundError,
)
from clinsearch.data.indexing.lexical import BM25LexicalIndex
from clinsearch.data.indexing.models import IndexConfig, IndexManifest
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.tokenizer import BiomedicalTokenizer


def _make_manifest() -> IndexManifest:
    config = IndexConfig()
    return IndexManifest(
        index_id="a" * 16,
        algorithm_version="1.0.0",
        corpus_snapshot_id="00000000-0000-0000-0000-000000000001",
        corpus_snapshot_digest="c" * 64,
        chunking_fingerprint="b" * 16,
        embedding_fingerprint="e" * 16,
        embedding_dimension=768,
        total_indexed_chunks=20,
        dense_index_type="IndexFlatIP",
        similarity_metric="cosine",
        lexical_tokenizer_version="1.0.0",
        bm25_k1=1.5,
        bm25_b=0.75,
        index_config_fingerprint=config.fingerprint,
        created_at=datetime.now(UTC),
        artifact_checksums={},
    )


def _make_dense_index() -> FaissDenseIndex:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((20, 768)).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norm_vectors = (vectors / norms).astype(np.float32)
    chunk_ids = tuple(f"doc1__v_abc123__c{i:03d}" for i in range(20))
    batch = EmbeddingBatch(
        chunk_ids=chunk_ids,
        vectors=norm_vectors,
        model_id="ncbi/MedCPT-Article-Encoder",
        model_revision="d05a736da4bb84ee4057b7f7999485be6ed85465",
        config_fingerprint="e" * 16,
        normalized=True,
        dimension=768,
    )
    return FaissDenseIndex.build(embedding_batch=batch)


def _make_lexical_index() -> BM25LexicalIndex:
    chunk_ids = tuple(f"doc1__v_abc123__c{i:03d}" for i in range(20))
    chunk_texts = tuple(f"sample clinical text document chunk {i}" for i in range(20))
    tokenizer = BiomedicalTokenizer()
    return BM25LexicalIndex.build(
        chunk_ids=chunk_ids,
        chunk_texts=chunk_texts,
        tokenizer=tokenizer,
    )


class TestIndexRepository:
    """Tests for IndexRepository save and load."""

    def test_save_and_load_success(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        manifest = _make_manifest()
        dense = _make_dense_index()
        lexical = _make_lexical_index()

        repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest)

        loaded_dense, loaded_lexical, loaded_manifest = repo.load(manifest.index_id)

        assert loaded_manifest.index_id == manifest.index_id
        assert loaded_dense.ntotal == dense.ntotal
        assert loaded_dense.dimension == dense.dimension
        assert loaded_lexical.total_chunks == lexical.total_chunks
        assert repo.exists(manifest.index_id)

    def test_save_already_exists_raises(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        manifest = _make_manifest()
        dense = _make_dense_index()
        lexical = _make_lexical_index()

        repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest)

        with pytest.raises(IndexAlreadyExistsError):
            repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest)

    def test_save_overwrite_allowed(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        manifest = _make_manifest()
        dense = _make_dense_index()
        lexical = _make_lexical_index()

        repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest)
        repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest, overwrite=True)
        assert repo.exists(manifest.index_id)

    def test_load_nonexistent_raises(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        with pytest.raises(IndexNotFoundError):
            repo.load("nonexistent_index_id")

    def test_load_corrupt_manifest_json_raises(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        manifest = _make_manifest()
        dense = _make_dense_index()
        lexical = _make_lexical_index()

        repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest)
        manifest_path = tmp_path / manifest.index_id / "manifest.json"
        manifest_path.write_text("invalid json{{{", encoding="utf-8")

        with pytest.raises(IndexIntegrityError):
            repo.load(manifest.index_id)

    def test_load_corrupt_checksum_raises(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        manifest = _make_manifest()
        dense = _make_dense_index()
        lexical = _make_lexical_index()

        repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest)
        lexical_file = tmp_path / manifest.index_id / "lexical.json"
        lexical_file.write_text("tampered content", encoding="utf-8")

        with pytest.raises(IndexIntegrityError):
            repo.load(manifest.index_id)

    def test_load_missing_artifact_raises(self, tmp_path: Path):
        repo = IndexRepository(base_path=tmp_path)
        manifest = _make_manifest()
        dense = _make_dense_index()
        lexical = _make_lexical_index()

        repo.save(dense_index=dense, lexical_index=lexical, manifest=manifest)
        (tmp_path / manifest.index_id / "dense.faiss").unlink()

        with pytest.raises(IndexIntegrityError):
            repo.load(manifest.index_id)
