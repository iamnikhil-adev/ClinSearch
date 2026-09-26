"""Pydantic domain models for biomedical document chunking."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from clinsearch.data.chunking.exceptions import InvalidChunkConfigurationError
from clinsearch.data.models.supporting import BaseDomainModel


class TitleContextStrategy(StrEnum):
    """Strategy for incorporating document title into retrieval chunks."""

    SEPARATE = "separate"  # Title emitted as independent chunk (chunk_index 0)
    PREPEND = "prepend"  # Title prepended as context header to each section chunk
    OMIT = "omit"  # Title is omitted from chunks (only abstract is chunked)


class SourceSpan(BaseDomainModel):
    """Exact character offset range into a canonical source document field."""

    source_type: Literal["title", "abstract"] = Field(
        description="Canonical document field where the source text originates."
    )
    section_index: int | None = Field(
        default=None,
        description=(
            "Zero-based index into document.abstract. Strictly None if source_type == 'title'."
        ),
    )
    start_char: int = Field(
        ge=0,
        description="Inclusive start character offset within the canonical source text string.",
    )
    end_char: int = Field(
        ge=0,
        description="Exclusive end character offset within the canonical source text string.",
    )

    @model_validator(mode="after")
    def validate_span_invariants(self) -> SourceSpan:
        """Validate source span boundary and type invariants."""
        if self.start_char > self.end_char:
            raise ValueError(
                f"Invalid SourceSpan: start_char ({self.start_char}) "
                f"must be <= end_char ({self.end_char})."
            )

        if self.source_type == "title" and self.section_index is not None:
            raise ValueError("SourceSpan with source_type='title' must have section_index=None.")
        if self.source_type == "abstract" and (
            self.section_index is None or self.section_index < 0
        ):
            raise ValueError(
                "SourceSpan with source_type='abstract' must have a non-negative section_index."
            )

        return self


class ChunkMetadata(BaseDomainModel):
    """Traceability, document provenance, and filter attributes for a chunk."""

    source_spans: tuple[SourceSpan, ...] = Field(
        default=(),
        description="Ordered sequence of exact source character spans composing this chunk.",
    )
    section_labels: tuple[str, ...] = Field(
        default=(),
        description="Source section labels associated with this chunk (e.g. ('METHODS',)).",
    )
    is_title_chunk: bool = Field(
        default=False,
        description="True if this chunk contains only the document title.",
    )
    is_continuation: bool = Field(
        default=False,
        description="True if this chunk is a continuation of a subdivided section.",
    )
    overlap_chars: int = Field(
        default=0,
        ge=0,
        description="Number of leading characters in text that overlap with the preceding chunk.",
    )
    pmid: str | None = Field(
        default=None,
        description="Normalized PubMed identifier of source document.",
    )
    doi: str | None = Field(
        default=None,
        description="Normalized Digital Object Identifier of source document.",
    )
    pmcid: str | None = Field(
        default=None,
        description="PubMed Central identifier of source document.",
    )
    journal_title: str | None = Field(
        default=None,
        description="Publication journal title.",
    )
    publication_year: int | None = Field(
        default=None,
        description="Publication year.",
    )
    mesh_terms: tuple[str, ...] = Field(
        default=(),
        description=(
            "All Medical Subject Headings (descriptor_type=='mesh') in source document order."
        ),
    )
    publication_types: tuple[str, ...] = Field(
        default=(),
        description="Source-declared publication types.",
    )

    @field_validator("source_spans", mode="before")
    @classmethod
    def coerce_spans_tuple(cls, v: Any) -> tuple[SourceSpan, ...]:
        if v is None:
            return ()
        if isinstance(v, (list, tuple, set)):
            return tuple(v)
        return (v,)

    @field_validator("section_labels", "mesh_terms", "publication_types", mode="before")
    @classmethod
    def coerce_str_tuple(cls, v: Any) -> tuple[str, ...]:
        if v is None:
            return ()
        if isinstance(v, (list, tuple, set)):
            return tuple(str(x) for x in v)
        return (str(v),)


class DocumentChunk(BaseDomainModel):
    """Immutable, retrieval-ready chunk derived from a BiomedicalDocument.

    Features deterministic, collision-resistant identity.
    """

    chunk_id: str = Field(
        description=(
            "Opaque, deterministic string identifier suitable as a downstream "
            "index/vector-store key: <doc_id>__v_<fingerprint>__c<index:03d>."
        ),
    )
    document_id: str = Field(
        description="Canonical document identifier matching BiomedicalDocument.document_id."
    )
    chunk_index: int = Field(
        ge=0,
        description="Zero-based sequence index of the chunk within the document.",
    )
    text: str = Field(
        min_length=1,
        description="Cleaned, retrievable text payload for lexical and dense indexing.",
    )
    metadata: ChunkMetadata = Field(description="Traceability and filter metadata.")
    character_count: int = Field(ge=1, description="Exact character count of text.")
    word_count: int = Field(ge=1, description="Whitespace-delimited word count of text.")
    estimated_token_count: int = Field(
        ge=1,
        description="Canonical token estimate: max(1, (len(text) + 2) // 4).",
    )
    schema_version: str = Field(
        default="1.0.0",
        description="DocumentChunk schema specification version.",
    )
    chunker_version: str = Field(
        description="Composite version string: v<algorithm_version>_<fingerprint>.",
    )


class ChunkingConfig(BaseDomainModel):
    """Configuration governing deterministic document chunking."""

    target_chars: int = Field(
        default=1000,
        ge=50,
        le=5000,
        description="Target chunk size in characters.",
    )
    max_chars: int = Field(
        default=1200,
        ge=100,
        le=10000,
        description="Strict maximum chunk ceiling in characters. Never violated.",
    )
    min_chars: int = Field(
        default=200,
        ge=20,
        le=2000,
        description="Minimum chunk size threshold below which section merging is considered.",
    )
    overlap_sentences: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Number of complete sentences to overlap when subdividing a single section.",
    )
    title_strategy: TitleContextStrategy = Field(
        default=TitleContextStrategy.SEPARATE,
        description="Policy for including document title in chunks.",
    )
    merge_small_sections: bool = Field(
        default=True,
        description="If True, greedy merging combines small consecutive sections <= target_chars.",
    )
    preserve_section_labels: bool = Field(
        default=True,
        description="If True, prefixes section text with source label (e.g. 'METHODS: ').",
    )
    algorithm_version: str = Field(
        default="1.0.0",
        description="Chunking algorithm implementation version.",
    )
    config_version: str = Field(
        default="1.0.0",
        description="Configuration specification version.",
    )

    @model_validator(mode="after")
    def validate_size_invariants(self) -> ChunkingConfig:
        """Validate size ordering constraints."""
        if not (self.min_chars <= self.target_chars <= self.max_chars):
            raise InvalidChunkConfigurationError(
                f"Invalid ChunkingConfig size bounds: min_chars ({self.min_chars}) "
                f"must be <= target_chars ({self.target_chars}) <= max_chars ({self.max_chars})."
            )
        return self

    @property
    def fingerprint(self) -> str:
        """16-character collision-resistant SHA-256 fingerprint.

        Derived deterministically from algorithm_version and canonical config values.
        """
        payload = {
            "algorithm_version": self.algorithm_version,
            "config_version": self.config_version,
            "max_chars": self.max_chars,
            "merge_small_sections": self.merge_small_sections,
            "min_chars": self.min_chars,
            "overlap_sentences": self.overlap_sentences,
            "preserve_section_labels": self.preserve_section_labels,
            "target_chars": self.target_chars,
            "title_strategy": self.title_strategy.value,
        }
        canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()[:16]

    @property
    def chunker_version(self) -> str:
        """Composite chunker version string: v<algorithm_version>_<fingerprint>."""
        return f"v{self.algorithm_version}_{self.fingerprint}"
