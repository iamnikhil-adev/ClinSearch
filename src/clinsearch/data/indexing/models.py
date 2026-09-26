"""Domain models for the indexing layer.

Separates reusable index configuration (IndexConfig) from corpus-specific
build provenance (IndexBuildIdentity). Index identity (index_id) derives
deterministically from IndexBuildIdentity, excluding wall-clock timestamps.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import Field, field_validator

from clinsearch.data.models.supporting import BaseDomainModel


class IndexConfig(BaseDomainModel):
    """Reusable index semantic configuration.

    Contains parameters governing index behavior that could be reused across
    different corpora. The semantic fingerprint captures all settings that
    affect index construction and search semantics.
    """

    algorithm_version: str = Field(
        default="1.0.0",
        description="Index algorithm specification version.",
    )
    dense_index_type: Literal["IndexFlatIP"] = Field(
        default="IndexFlatIP",
        description="FAISS index type for dense vector retrieval.",
    )
    similarity_metric: Literal["inner_product"] = Field(
        default="inner_product",
        description="Similarity metric for dense retrieval.",
    )
    lexical_tokenizer_version: str = Field(
        default="1.0.0",
        description="BiomedicalTokenizer version for lexical indexing.",
    )
    bm25_k1: float = Field(
        default=1.5,
        gt=0.0,
        description="BM25 term frequency saturation parameter.",
    )
    bm25_b: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="BM25 length normalization parameter.",
    )

    @property
    def fingerprint(self) -> str:
        """16-character collision-resistant SHA-256 fingerprint of index semantics.

        Includes all parameters that affect index construction and search behavior.
        """
        payload = {
            "algorithm_version": self.algorithm_version,
            "bm25_b": self.bm25_b,
            "bm25_k1": self.bm25_k1,
            "dense_index_type": self.dense_index_type,
            "lexical_tokenizer_version": self.lexical_tokenizer_version,
            "similarity_metric": self.similarity_metric,
        }
        canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()[:16]


class IndexBuildIdentity(BaseDomainModel):
    """Corpus-specific provenance binding for a built index.

    Captures the exact combination of corpus snapshot, chunking config,
    embedding config, and index config that produced the index artifacts.
    The ``index_id`` property derives deterministically from these inputs.
    """

    corpus_snapshot_digest: str = Field(
        description="SHA-256 digest of the source corpus snapshot.",
    )
    chunking_fingerprint: str = Field(
        description="16-character chunking configuration fingerprint.",
    )
    embedding_fingerprint: str = Field(
        description="16-character embedding configuration fingerprint.",
    )
    index_config_fingerprint: str = Field(
        description="16-character index configuration fingerprint.",
    )

    @property
    def index_id(self) -> str:
        """16-character deterministic index identity.

        Derived from SHA-256 of canonical JSON serialization of all
        provenance fields. Wall-clock timestamps are excluded.
        """
        payload = {
            "chunking_fingerprint": self.chunking_fingerprint,
            "corpus_snapshot_digest": self.corpus_snapshot_digest,
            "embedding_fingerprint": self.embedding_fingerprint,
            "index_config_fingerprint": self.index_config_fingerprint,
        }
        canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()[:16]


class IndexManifest(BaseDomainModel):
    """Full provenance manifest for a persisted index.

    Recorded in ``manifest.json`` alongside index artifacts. Contains all
    information needed to validate artifact integrity and provenance on load.
    """

    index_id: str = Field(
        description="16-character deterministic index identity.",
    )
    index_schema_version: str = Field(
        default="1.0.0",
        description="Index persistence schema version.",
    )
    algorithm_version: str = Field(
        description="Index algorithm specification version.",
    )
    corpus_snapshot_id: str = Field(
        description="UUID4 string identifying the source corpus snapshot.",
    )
    corpus_snapshot_digest: str = Field(
        description="SHA-256 digest of the source corpus snapshot.",
    )
    chunking_fingerprint: str = Field(
        description="16-character chunking configuration fingerprint.",
    )
    embedding_fingerprint: str = Field(
        description="16-character embedding configuration fingerprint.",
    )
    embedding_dimension: int = Field(
        ge=1,
        description="Vector embedding dimensionality.",
    )
    total_indexed_chunks: int = Field(
        ge=0,
        description="Total number of indexed chunks.",
    )
    dense_index_type: str = Field(
        description="FAISS index type identifier.",
    )
    similarity_metric: str = Field(
        description="Similarity metric used for dense retrieval.",
    )
    lexical_tokenizer_version: str = Field(
        description="BiomedicalTokenizer version for lexical index.",
    )
    bm25_k1: float = Field(
        description="BM25 term frequency saturation parameter.",
    )
    bm25_b: float = Field(
        description="BM25 length normalization parameter.",
    )
    index_config_fingerprint: str = Field(
        description="16-character index configuration fingerprint.",
    )
    created_at: datetime = Field(
        description="UTC timestamp of index creation.",
    )
    artifact_checksums: dict[str, str] = Field(
        default_factory=dict,
        description="SHA-256 hex digests of persisted artifact files.",
    )

    @field_validator("artifact_checksums", mode="before")
    @classmethod
    def coerce_checksums(cls, v: Any) -> dict[str, str]:
        """Ensure artifact_checksums is a dict of strings."""
        if v is None:
            return {}
        if isinstance(v, dict):
            return {str(k): str(val) for k, val in v.items()}
        return {}


class DenseCandidate(BaseDomainModel):
    """Dense search result record.

    Represents a single candidate from FAISS IndexFlatIP nearest-neighbor
    search with cosine similarity scoring (via inner product on L2-normalized
    vectors).
    """

    chunk_id: str = Field(
        description="Authoritative chunk identifier.",
    )
    score: float = Field(
        description="Cosine similarity score in range [-1.0, 1.0].",
    )
    rank: int = Field(
        ge=1,
        description="1-based rank position in the result list.",
    )


class LexicalCandidate(BaseDomainModel):
    """Lexical search result record.

    Represents a single candidate from Okapi BM25 lexical scoring.
    """

    chunk_id: str = Field(
        description="Authoritative chunk identifier.",
    )
    score: float = Field(
        description="Non-negative Okapi BM25 score.",
    )
    rank: int = Field(
        ge=1,
        description="1-based rank position in the result list.",
    )
