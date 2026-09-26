"""Unit tests for biomedical document chunking domain models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from clinsearch.data.chunking.exceptions import InvalidChunkConfigurationError
from clinsearch.data.chunking.models import (
    ChunkingConfig,
    ChunkMetadata,
    DocumentChunk,
    SourceSpan,
    TitleContextStrategy,
)


class TestSourceSpan:
    """Tests for SourceSpan validation and invariants."""

    def test_valid_title_span(self) -> None:
        span = SourceSpan(source_type="title", section_index=None, start_char=0, end_char=50)
        assert span.source_type == "title"
        assert span.section_index is None
        assert span.start_char == 0
        assert span.end_char == 50

    def test_valid_abstract_span(self) -> None:
        span = SourceSpan(source_type="abstract", section_index=2, start_char=10, end_char=100)
        assert span.source_type == "abstract"
        assert span.section_index == 2
        assert span.start_char == 10
        assert span.end_char == 100

    def test_negative_start_greater_than_end(self) -> None:
        with pytest.raises(ValidationError, match="start_char .* must be <= end_char"):
            SourceSpan(source_type="title", section_index=None, start_char=50, end_char=10)

    def test_negative_title_with_section_index(self) -> None:
        with pytest.raises(
            ValidationError, match="source_type='title' must have section_index=None"
        ):
            SourceSpan(source_type="title", section_index=0, start_char=0, end_char=50)

    def test_negative_abstract_without_section_index(self) -> None:
        with pytest.raises(
            ValidationError, match="source_type='abstract' must have a non-negative section_index"
        ):
            SourceSpan(source_type="abstract", section_index=None, start_char=0, end_char=50)

    def test_negative_abstract_with_negative_section_index(self) -> None:
        with pytest.raises(ValidationError, match="non-negative section_index"):
            SourceSpan(source_type="abstract", section_index=-1, start_char=0, end_char=50)


class TestChunkMetadata:
    """Tests for ChunkMetadata model."""

    def test_metadata_instantiation(self) -> None:
        span = SourceSpan(source_type="abstract", section_index=0, start_char=0, end_char=100)
        meta = ChunkMetadata(
            source_spans=(span,),
            section_labels=("METHODS",),
            mesh_terms=("Hypertension", "Therapy"),
            pmid="12345678",
        )

        assert len(meta.source_spans) == 1
        assert meta.section_labels == ("METHODS",)
        assert meta.mesh_terms == ("Hypertension", "Therapy")
        assert meta.pmid == "12345678"
        # Confirm document_id is not stored in ChunkMetadata
        assert not hasattr(meta, "document_id")


class TestDocumentChunk:
    """Tests for DocumentChunk model and properties."""

    def test_document_chunk_properties(self) -> None:
        meta = ChunkMetadata(
            source_spans=(SourceSpan(source_type="title", start_char=0, end_char=12),),
            is_title_chunk=True,
        )
        chunk = DocumentChunk(
            chunk_id="doc1__v_abc123__c000",
            document_id="doc1",
            chunk_index=0,
            text="Sample Title",
            metadata=meta,
            character_count=12,
            word_count=2,
            estimated_token_count=3,
            chunker_version="v1.0.0_abc123",
        )

        assert chunk.chunk_id == "doc1__v_abc123__c000"
        assert chunk.document_id == "doc1"
        assert chunk.character_count == 12
        assert chunk.word_count == 2
        assert chunk.estimated_token_count == 3
        assert chunk.schema_version == "1.0.0"


class TestChunkingConfig:
    """Tests for ChunkingConfig validation and fingerprinting."""

    def test_valid_default_config(self) -> None:
        config = ChunkingConfig()
        assert config.target_chars == 1000
        assert config.max_chars == 1200
        assert config.min_chars == 200
        assert len(config.fingerprint) == 16
        assert config.chunker_version.startswith("v1.0.0_")

    def test_ordering_invariant_violation(self) -> None:
        with pytest.raises(
            InvalidChunkConfigurationError, match="Invalid ChunkingConfig size bounds"
        ):
            ChunkingConfig(min_chars=1500, target_chars=1000, max_chars=1200)

        with pytest.raises(
            InvalidChunkConfigurationError, match="Invalid ChunkingConfig size bounds"
        ):
            ChunkingConfig(min_chars=200, target_chars=1500, max_chars=1200)

    def test_fingerprint_sensitivity_to_algorithm_version(self) -> None:
        """Changing algorithm_version must change the fingerprint."""
        config1 = ChunkingConfig(algorithm_version="1.0.0")
        config2 = ChunkingConfig(algorithm_version="1.0.1")

        assert config1.fingerprint != config2.fingerprint
        assert config1.chunker_version != config2.chunker_version

    def test_fingerprint_sensitivity_to_config_values(self) -> None:
        """Changing any configuration parameter must change the fingerprint."""
        base = ChunkingConfig()
        cfg_target = ChunkingConfig(target_chars=800)
        cfg_strategy = ChunkingConfig(title_strategy=TitleContextStrategy.PREPEND)
        cfg_overlap = ChunkingConfig(overlap_sentences=2)

        assert base.fingerprint != cfg_target.fingerprint
        assert base.fingerprint != cfg_strategy.fingerprint
        assert base.fingerprint != cfg_overlap.fingerprint

    def test_fingerprint_determinism(self) -> None:
        """Identical configurations must produce identical fingerprints."""
        config1 = ChunkingConfig(target_chars=900, max_chars=1100)
        config2 = ChunkingConfig(target_chars=900, max_chars=1100)

        assert config1.fingerprint == config2.fingerprint
        assert config1.chunker_version == config2.chunker_version
