"""Domain models and data envelopes for the biomedical retrieval layer."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import Field, field_validator, model_validator

from clinsearch.data.models.supporting import BaseDomainModel


class FusionStrategy(StrEnum):
    """Supported candidate fusion and ranking strategies."""

    HYBRID_RRF = "hybrid_rrf"
    DENSE_ONLY = "dense_only"
    LEXICAL_ONLY = "lexical_only"


class RetrievalConfig(BaseDomainModel):
    """Configuration governing multi-stage retrieval depths, fusion, and reranking."""

    dense_top_k: int = Field(default=100, ge=1, description="Top-k dense candidates requested.")
    lexical_top_k: int = Field(default=100, ge=1, description="Top-k lexical candidates requested.")
    fusion_top_k: int = Field(
        default=50, ge=1, description="Candidate cutoff retained after fusion."
    )
    rerank_top_k: int = Field(
        default=20, ge=1, description="Candidate cutoff sent to cross-encoder."
    )
    final_top_k: int = Field(default=10, ge=1, description="Final evidence items returned.")
    fusion_strategy: FusionStrategy = Field(
        default=FusionStrategy.HYBRID_RRF, description="Fusion algorithm to apply."
    )
    rrf_k: int = Field(default=60, ge=1, description="Smoothing constant k for RRF.")
    use_reranker: bool = Field(
        default=True, description="Whether to apply cross-encoder reranking after fusion."
    )

    @model_validator(mode="after")
    def validate_depth_hierarchy(self) -> RetrievalConfig:
        """Validate logical ordering of retrieval candidate limits."""
        if self.final_top_k > self.fusion_top_k:
            raise ValueError(
                f"final_top_k ({self.final_top_k}) cannot exceed "
                f"fusion_top_k ({self.fusion_top_k})."
            )
        if self.use_reranker and self.final_top_k > self.rerank_top_k:
            raise ValueError(
                f"final_top_k ({self.final_top_k}) cannot exceed "
                f"rerank_top_k ({self.rerank_top_k})."
            )
        return self

    @property
    def fingerprint(self) -> str:
        """Deterministic 16-character SHA-256 fingerprint of the configuration."""
        data = {
            "dense_top_k": self.dense_top_k,
            "lexical_top_k": self.lexical_top_k,
            "fusion_top_k": self.fusion_top_k,
            "rerank_top_k": self.rerank_top_k,
            "final_top_k": self.final_top_k,
            "fusion_strategy": self.fusion_strategy.value,
            "rrf_k": self.rrf_k,
            "use_reranker": self.use_reranker,
        }
        canonical_json = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]


class UnifiedCandidate(BaseDomainModel):
    """Candidate representation in the unified, deduplicated candidate pool (Stage C)."""

    chunk_id: str
    document_id: str
    dense_score: float | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    lexical_rank: int | None = None
    in_dense: bool = False
    in_lexical: bool = False


class FusedCandidate(BaseDomainModel):
    """Candidate after score fusion (Stage D)."""

    chunk_id: str
    document_id: str
    fusion_score: float
    fusion_rank: int = Field(ge=1)
    in_dense: bool
    in_lexical: bool
    dense_score: float | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    lexical_rank: int | None = None


class RerankedCandidate(BaseDomainModel):
    """Candidate after cross-encoder reranking (Stage E)."""

    chunk_id: str
    document_id: str
    rerank_score: float
    rerank_rank: int = Field(ge=1)
    fusion_score: float
    fusion_rank: int
    in_dense: bool
    in_lexical: bool
    dense_score: float | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    lexical_rank: int | None = None


class RetrievalResult(BaseDomainModel):
    """Immutable result envelope for a single query retrieval execution."""

    query_id: str
    query_text: str
    query_config_fingerprint: str
    index_id: str
    fusion_strategy: str
    reranker_model_id: str | None = None
    reranker_model_revision: str | None = None
    reranker_config_fingerprint: str | None = None
    candidates: tuple[RerankedCandidate | FusedCandidate, ...] = Field(default=())
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    created_at: datetime

    @field_validator("candidates", mode="before")
    @classmethod
    def coerce_candidates_tuple(cls, v: Any) -> tuple[Any, ...]:
        if v is None:
            return ()
        if isinstance(v, (list, tuple)):
            return tuple(v)
        return (v,)
