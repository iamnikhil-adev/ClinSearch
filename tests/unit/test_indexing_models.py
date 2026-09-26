"""Unit tests for indexing domain models.

Tests IndexConfig fingerprint stability, IndexBuildIdentity deterministic
index_id derivation, IndexManifest validation, and DenseCandidate/LexicalCandidate
immutability.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from clinsearch.data.indexing.models import (
    DenseCandidate,
    IndexBuildIdentity,
    IndexConfig,
    IndexManifest,
    LexicalCandidate,
)


class TestIndexConfig:
    """Tests for IndexConfig domain model."""

    def test_default_values(self):
        config = IndexConfig()
        assert config.algorithm_version == "1.0.0"
        assert config.dense_index_type == "IndexFlatIP"
        assert config.similarity_metric == "inner_product"
        assert config.lexical_tokenizer_version == "1.0.0"
        assert config.bm25_k1 == 1.5
        assert config.bm25_b == 0.75

    def test_fingerprint_is_16_hex_chars(self):
        config = IndexConfig()
        assert len(config.fingerprint) == 16
        assert all(c in "0123456789abcdef" for c in config.fingerprint)

    def test_fingerprint_deterministic(self):
        config1 = IndexConfig()
        config2 = IndexConfig()
        assert config1.fingerprint == config2.fingerprint

    def test_fingerprint_changes_with_algorithm_version(self):
        config1 = IndexConfig(algorithm_version="1.0.0")
        config2 = IndexConfig(algorithm_version="2.0.0")
        assert config1.fingerprint != config2.fingerprint

    def test_fingerprint_changes_with_bm25_k1(self):
        config1 = IndexConfig(bm25_k1=1.5)
        config2 = IndexConfig(bm25_k1=2.0)
        assert config1.fingerprint != config2.fingerprint

    def test_fingerprint_changes_with_bm25_b(self):
        config1 = IndexConfig(bm25_b=0.75)
        config2 = IndexConfig(bm25_b=0.5)
        assert config1.fingerprint != config2.fingerprint

    def test_fingerprint_changes_with_tokenizer_version(self):
        config1 = IndexConfig(lexical_tokenizer_version="1.0.0")
        config2 = IndexConfig(lexical_tokenizer_version="2.0.0")
        assert config1.fingerprint != config2.fingerprint

    def test_frozen_model(self):
        config = IndexConfig()
        with pytest.raises(ValidationError):
            config.bm25_k1 = 2.0


class TestIndexBuildIdentity:
    """Tests for IndexBuildIdentity domain model."""

    def _make_identity(self, **kwargs: Any) -> IndexBuildIdentity:
        defaults = {
            "corpus_snapshot_digest": "a" * 64,
            "chunking_fingerprint": "b" * 16,
            "embedding_fingerprint": "c" * 16,
            "index_config_fingerprint": "d" * 16,
        }
        defaults.update(kwargs)
        return IndexBuildIdentity(**defaults)

    def test_index_id_is_16_hex_chars(self):
        identity = self._make_identity()
        assert len(identity.index_id) == 16
        assert all(c in "0123456789abcdef" for c in identity.index_id)

    def test_index_id_deterministic(self):
        """Same inputs must always produce the same index_id."""
        id1 = self._make_identity()
        id2 = self._make_identity()
        assert id1.index_id == id2.index_id

    def test_index_id_changes_with_corpus_digest(self):
        id1 = self._make_identity(corpus_snapshot_digest="a" * 64)
        id2 = self._make_identity(corpus_snapshot_digest="x" * 64)
        assert id1.index_id != id2.index_id

    def test_index_id_changes_with_chunking_fingerprint(self):
        id1 = self._make_identity(chunking_fingerprint="b" * 16)
        id2 = self._make_identity(chunking_fingerprint="y" * 16)
        assert id1.index_id != id2.index_id

    def test_index_id_changes_with_embedding_fingerprint(self):
        id1 = self._make_identity(embedding_fingerprint="c" * 16)
        id2 = self._make_identity(embedding_fingerprint="z" * 16)
        assert id1.index_id != id2.index_id

    def test_index_id_changes_with_index_config_fingerprint(self):
        id1 = self._make_identity(index_config_fingerprint="d" * 16)
        id2 = self._make_identity(index_config_fingerprint="w" * 16)
        assert id1.index_id != id2.index_id


class TestIndexManifest:
    """Tests for IndexManifest domain model."""

    def _make_manifest(self, **kwargs: Any) -> IndexManifest:
        from datetime import UTC, datetime

        defaults = {
            "index_id": "a" * 16,
            "algorithm_version": "1.0.0",
            "corpus_snapshot_id": "uuid-string",
            "corpus_snapshot_digest": "b" * 64,
            "chunking_fingerprint": "c" * 16,
            "embedding_fingerprint": "d" * 16,
            "embedding_dimension": 768,
            "total_indexed_chunks": 100,
            "dense_index_type": "IndexFlatIP",
            "similarity_metric": "inner_product",
            "lexical_tokenizer_version": "1.0.0",
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "index_config_fingerprint": "e" * 16,
            "created_at": datetime.now(UTC),
            "artifact_checksums": {"dense.faiss": "f" * 64},
        }
        defaults.update(kwargs)
        return IndexManifest.model_validate(defaults)

    def test_manifest_creation(self):
        manifest = self._make_manifest()
        assert manifest.index_id == "a" * 16
        assert manifest.embedding_dimension == 768
        assert manifest.total_indexed_chunks == 100

    def test_manifest_default_schema_version(self):
        manifest = self._make_manifest()
        assert manifest.index_schema_version == "1.0.0"

    def test_manifest_checksums_coercion_none(self):
        manifest = self._make_manifest(artifact_checksums=None)
        assert manifest.artifact_checksums == {}


class TestDenseCandidate:
    """Tests for DenseCandidate domain model."""

    def test_creation(self):
        c = DenseCandidate(chunk_id="chunk1", score=0.95, rank=1)
        assert c.chunk_id == "chunk1"
        assert c.score == pytest.approx(0.95)
        assert c.rank == 1

    def test_rank_must_be_positive(self):
        with pytest.raises(ValidationError):
            DenseCandidate(chunk_id="chunk1", score=0.5, rank=0)

    def test_frozen(self):
        c = DenseCandidate(chunk_id="chunk1", score=0.5, rank=1)
        with pytest.raises(ValidationError):
            c.score = 0.9


class TestLexicalCandidate:
    """Tests for LexicalCandidate domain model."""

    def test_creation(self):
        c = LexicalCandidate(chunk_id="chunk1", score=3.5, rank=1)
        assert c.chunk_id == "chunk1"
        assert c.score == 3.5
        assert c.rank == 1

    def test_rank_must_be_positive(self):
        with pytest.raises(ValidationError):
            LexicalCandidate(chunk_id="chunk1", score=1.0, rank=0)

    def test_frozen(self):
        c = LexicalCandidate(chunk_id="chunk1", score=1.0, rank=1)
        with pytest.raises(ValidationError):
            c.rank = 2
