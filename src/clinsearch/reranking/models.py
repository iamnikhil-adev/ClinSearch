"""Configuration and domain models for the reranking layer."""

from __future__ import annotations

import hashlib
import json

from pydantic import Field

from clinsearch.data.models.supporting import BaseDomainModel


class RerankerConfig(BaseDomainModel):
    """Configuration governing cross-encoder candidate reranking.

    Pinned immutable default model: ncbi/MedCPT-Cross-Encoder at revision
    71caf65d4927987813984f54c284405a13fcca49.
    """

    model_id: str = Field(
        default="ncbi/MedCPT-Cross-Encoder",
        description="Hugging Face model repository identifier.",
    )
    model_revision: str = Field(
        default="71caf65d4927987813984f54c284405a13fcca49",
        description="Exact immutable commit SHA for model weights and tokenizer.",
    )
    max_length: int = Field(
        default=512,
        ge=64,
        le=512,
        description="Maximum sequence length for tokenized query-chunk pairs.",
    )
    batch_size: int = Field(
        default=16,
        ge=1,
        le=128,
        description="Mini-batch size for cross-encoder inference.",
    )
    device: str = Field(
        default="cpu",
        description="Execution device: 'cpu' or 'cuda'.",
    )

    @property
    def fingerprint(self) -> str:
        """Deterministic 16-character SHA-256 fingerprint of the semantic reranker configuration."""
        data = {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "max_length": self.max_length,
        }
        canonical_json = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]
