"""Unit tests for biomedical embedding domain models, validation, and fingerprinting."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from clinsearch.data.embeddings import (
    DimensionMismatchError,
    DuplicateChunkIdError,
    EmbeddingBatch,
    EmbeddingConfig,
    InvalidEmbeddingConfigurationError,
    QueryEmbedding,
)


class TestEmbeddingConfig:
    """Tests for EmbeddingConfig bounds, semantic fingerprint, and execution provenance."""

    def test_default_config(self) -> None:
        cfg = EmbeddingConfig()
        assert cfg.provider == "medcpt"
        assert cfg.document_model_id == "ncbi/MedCPT-Article-Encoder"
        assert cfg.query_model_id == "ncbi/MedCPT-Query-Encoder"
        assert cfg.document_model_revision == "d05a736da4bb84ee4057b7f7999485be6ed85465"
        assert cfg.query_model_revision == "d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc"
        assert cfg.max_input_tokens == 512
        assert cfg.normalize_embeddings is True
        assert cfg.batch_size == 32
        assert cfg.device == "cpu"
        assert len(cfg.fingerprint) == 16

    def test_validation_bounds(self) -> None:
        with pytest.raises(ValidationError):
            EmbeddingConfig(max_input_tokens=0)

        with pytest.raises(ValidationError):
            EmbeddingConfig(max_input_tokens=513)

        with pytest.raises(ValidationError):
            EmbeddingConfig(batch_size=0)

    def test_fingerprint_excludes_execution_provenance(self) -> None:
        """Batch size and device changes must NOT alter semantic embedding fingerprint."""
        base = EmbeddingConfig(batch_size=32, device="cpu")
        alt_batch = EmbeddingConfig(batch_size=64, device="cpu")
        alt_device = EmbeddingConfig(batch_size=32, device="cuda")

        assert base.fingerprint == alt_batch.fingerprint
        assert base.fingerprint == alt_device.fingerprint

    def test_fingerprint_sensitivity_to_model_revisions(self) -> None:
        """Separate document and query model revisions must independently alter fingerprint."""
        base = EmbeddingConfig()
        doc_rev = EmbeddingConfig(document_model_revision="commit_sha_doc_123")
        query_rev = EmbeddingConfig(query_model_revision="commit_sha_query_456")

        assert base.fingerprint != doc_rev.fingerprint
        assert base.fingerprint != query_rev.fingerprint
        assert doc_rev.fingerprint != query_rev.fingerprint

    def test_fingerprint_sensitivity_to_semantic_parameters(self) -> None:
        """Parameters affecting output vector values must alter the semantic fingerprint."""
        base = EmbeddingConfig()
        cfg_tokens = EmbeddingConfig(max_input_tokens=256)
        cfg_norm = EmbeddingConfig(normalize_embeddings=False)
        cfg_pool = EmbeddingConfig(pooling_strategy="mean")
        cfg_dtype = EmbeddingConfig(dtype="float16")
        cfg_version = EmbeddingConfig(algorithm_version="1.0.1")

        assert base.fingerprint != cfg_tokens.fingerprint
        assert base.fingerprint != cfg_norm.fingerprint
        assert base.fingerprint != cfg_pool.fingerprint
        assert base.fingerprint != cfg_dtype.fingerprint
        assert base.fingerprint != cfg_version.fingerprint


class TestEmbeddingBatch:
    """Tests for EmbeddingBatch envelopes, duplicate chunk rejection, and array invariants."""

    def test_valid_batch(self) -> None:
        v1 = np.ones(768, dtype=np.float32) / np.sqrt(768)
        v2 = np.ones(768, dtype=np.float32) / np.sqrt(768)
        vectors = np.stack([v1, v2], axis=0)

        batch = EmbeddingBatch(
            chunk_ids=("c1", "c2"),
            vectors=vectors,
            dimension=768,
            model_id="ncbi/MedCPT-Article-Encoder",
            model_revision="main",
            config_fingerprint="abc123def4567890",
            normalized=True,
        )

        assert len(batch) == 2
        assert batch.chunk_ids == ("c1", "c2")
        assert np.allclose(batch.get_vector("c1"), v1)
        assert np.allclose(batch.get_vector("c2"), v2)
        # Vector is frozen / read-only
        assert not batch.vectors.flags.writeable

    def test_get_vector_missing_chunk_id_raises(self) -> None:
        v = np.ones((1, 768), dtype=np.float32) / np.sqrt(768)
        batch = EmbeddingBatch(
            chunk_ids=("c1",),
            vectors=v,
            dimension=768,
            model_id="ncbi/MedCPT-Article-Encoder",
            model_revision="main",
            config_fingerprint="abc123def4567890",
            normalized=True,
        )
        with pytest.raises(KeyError, match="chunk_id 'missing' not found"):
            batch.get_vector("missing")

    def test_reject_duplicate_chunk_ids(self) -> None:
        """Every chunk_id in an EmbeddingBatch must be unique."""
        v = np.ones((2, 768), dtype=np.float32) / np.sqrt(768)
        with pytest.raises(DuplicateChunkIdError, match="Duplicate chunk_id rejected"):
            EmbeddingBatch(
                chunk_ids=("dup_c1", "dup_c1"),
                vectors=v,
                dimension=768,
                model_id="ncbi/MedCPT-Article-Encoder",
                model_revision="main",
                config_fingerprint="abc123def4567890",
                normalized=True,
            )

    def test_dimension_mismatch_raises(self) -> None:
        v_wrong_dim = np.ones((1, 512), dtype=np.float32)
        with pytest.raises(DimensionMismatchError, match="column dimension"):
            EmbeddingBatch(
                chunk_ids=("c1",),
                vectors=v_wrong_dim,
                dimension=768,
                model_id="ncbi/MedCPT-Article-Encoder",
                model_revision="main",
                config_fingerprint="abc123def4567890",
                normalized=False,
            )

    def test_row_count_mismatch_raises(self) -> None:
        v_wrong_rows = np.ones((2, 768), dtype=np.float32)
        with pytest.raises(DimensionMismatchError, match="row count"):
            EmbeddingBatch(
                chunk_ids=("c1",),
                vectors=v_wrong_rows,
                dimension=768,
                model_id="ncbi/MedCPT-Article-Encoder",
                model_revision="main",
                config_fingerprint="abc123def4567890",
                normalized=False,
            )

    def test_unnormalized_vectors_flagged_raises(self) -> None:
        v_unnorm = np.ones((1, 768), dtype=np.float32) * 5.0
        with pytest.raises(DimensionMismatchError, match="vector L2 norms deviate"):
            EmbeddingBatch(
                chunk_ids=("c1",),
                vectors=v_unnorm,
                dimension=768,
                model_id="ncbi/MedCPT-Article-Encoder",
                model_revision="main",
                config_fingerprint="abc123def4567890",
                normalized=True,
            )


class TestQueryEmbedding:
    """Tests for QueryEmbedding envelopes and invariants."""

    def test_valid_query_embedding(self) -> None:
        v = np.ones(768, dtype=np.float32) / np.sqrt(768)
        qe = QueryEmbedding(
            query_text="hypertension treatment guidelines",
            vector=v,
            dimension=768,
            model_id="ncbi/MedCPT-Query-Encoder",
            model_revision="main",
            config_fingerprint="abc123def4567890",
            normalized=True,
        )

        assert qe.query_text == "hypertension treatment guidelines"
        assert qe.dimension == 768
        assert not qe.vector.flags.writeable

    def test_empty_query_text_raises(self) -> None:
        v = np.ones(768, dtype=np.float32) / np.sqrt(768)
        with pytest.raises(ValidationError):
            QueryEmbedding(
                query_text="",
                vector=v,
                dimension=768,
                model_id="ncbi/MedCPT-Query-Encoder",
                model_revision="main",
                config_fingerprint="abc123def4567890",
                normalized=True,
            )

    def test_query_dimension_mismatch_raises(self) -> None:
        v_wrong = np.ones(512, dtype=np.float32)
        with pytest.raises(DimensionMismatchError, match="vector dimension"):
            QueryEmbedding(
                query_text="valid query",
                vector=v_wrong,
                dimension=768,
                model_id="ncbi/MedCPT-Query-Encoder",
                model_revision="main",
                config_fingerprint="abc123def4567890",
                normalized=False,
            )


def test_invalid_embedding_configuration_error() -> None:
    err = InvalidEmbeddingConfigurationError("Invalid max_input_tokens")
    assert str(err) == "Invalid max_input_tokens"
