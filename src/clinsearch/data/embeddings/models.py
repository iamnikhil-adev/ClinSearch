"""Domain models and data envelopes for the biomedical embeddings layer."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, cast

import numpy as np
from pydantic import ConfigDict, Field, field_validator, model_validator

from clinsearch.data.embeddings.exceptions import (
    DimensionMismatchError,
    DuplicateChunkIdError,
    InvalidEmbeddingConfigurationError,
)
from clinsearch.data.models.supporting import BaseDomainModel


class EmbeddingConfig(BaseDomainModel):
    """Configuration governing biomedical vector embedding generation.

    The semantic fingerprint derives strictly from parameters affecting vector representation,
    excluding execution parameters such as batch_size and hardware device.
    """

    provider: str = Field(
        default="medcpt",
        description="Underlying embedding provider identifier.",
    )
    document_model_id: str = Field(
        default="ncbi/MedCPT-Article-Encoder",
        description="Model identifier for document/chunk encoding.",
    )
    document_model_revision: str = Field(
        default="d05a736da4bb84ee4057b7f7999485be6ed85465",
        description="Exact model revision (commit SHA or release tag) for document encoder.",
    )
    query_model_id: str = Field(
        default="ncbi/MedCPT-Query-Encoder",
        description="Model identifier for query encoding.",
    )
    query_model_revision: str = Field(
        default="d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
        description="Exact model revision (commit SHA or release tag) for query encoder.",
    )
    max_input_tokens: int = Field(
        default=512,
        ge=1,
        le=512,
        description="Maximum sequence token length enforced by tokenizer truncation.",
    )
    normalize_embeddings: bool = Field(
        default=True,
        description="If True, unit-normalizes output vectors (L2 norm = 1.0).",
    )
    pooling_strategy: Literal["cls", "mean"] = Field(
        default="cls",
        description="Token pooling strategy to extract vector representation from hidden states.",
    )
    dtype: Literal["float32", "float16", "bfloat16"] = Field(
        default="float32",
        description="Floating-point precision for generated embeddings.",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        le=1024,
        description="Execution batch size. Runtime parameter excluded from semantic fingerprint.",
    )
    device: Literal["cpu", "cuda", "mps", "auto"] = Field(
        default="cpu",
        description="Execution device. Runtime parameter excluded from semantic fingerprint.",
    )
    algorithm_version: str = Field(
        default="1.0.0",
        description="Embedding algorithm specification version.",
    )

    @model_validator(mode="after")
    def validate_config(self) -> EmbeddingConfig:
        """Validate embedding configuration invariants."""
        if not (1 <= self.max_input_tokens <= 512):
            raise InvalidEmbeddingConfigurationError(
                f"max_input_tokens must be in range [1, 512], got {self.max_input_tokens}."
            )
        if self.batch_size < 1:
            raise InvalidEmbeddingConfigurationError(
                f"batch_size must be >= 1, got {self.batch_size}."
            )
        return self

    @property
    def fingerprint(self) -> str:
        """16-character collision-resistant SHA-256 semantic configuration fingerprint.

        Includes parameters that determine output vector values, excluding execution settings
        (batch_size and device) to avoid invalidating vector-space identity when execution
        parameters change.
        """
        payload = {
            "algorithm_version": self.algorithm_version,
            "document_model_id": self.document_model_id,
            "document_model_revision": self.document_model_revision,
            "dtype": self.dtype,
            "max_input_tokens": self.max_input_tokens,
            "normalize_embeddings": self.normalize_embeddings,
            "pooling_strategy": self.pooling_strategy,
            "provider": self.provider,
            "query_model_id": self.query_model_id,
            "query_model_revision": self.query_model_revision,
        }
        canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()[:16]


class EmbeddingBatch(BaseDomainModel):
    """Immutable envelope containing batched document/chunk embedding vectors and provenance."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    chunk_ids: tuple[str, ...] = Field(
        description="Ordered sequence of chunk IDs corresponding to rows in the vectors matrix.",
    )
    vectors: np.ndarray = Field(
        description="2D NumPy float32 array of shape (len(chunk_ids), dimension).",
    )
    dimension: int = Field(
        default=768,
        ge=1,
        description="Vector embedding dimensionality (768 for MedCPT).",
    )
    model_id: str = Field(
        description="Source model identifier used to produce these embeddings.",
    )
    model_revision: str = Field(
        description="Exact model revision used to produce these embeddings.",
    )
    config_fingerprint: str = Field(
        description="16-character semantic configuration fingerprint.",
    )
    normalized: bool = Field(
        description="True if vectors are L2-normalized unit vectors.",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        description="Execution batch size provenance.",
    )
    device: str = Field(
        default="cpu",
        description="Hardware execution device runtime provenance.",
    )

    @field_validator("chunk_ids", mode="before")
    @classmethod
    def coerce_chunk_ids(cls, v: Any) -> tuple[str, ...]:
        if isinstance(v, (list, tuple, set)):
            return tuple(str(x) for x in v)
        if isinstance(v, str):
            return (v,)
        return ()

    @field_validator("vectors", mode="before")
    @classmethod
    def validate_and_freeze_vectors(cls, v: Any) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            v = np.asarray(v, dtype=np.float32)
        else:
            if v.dtype != np.float32:
                v = v.astype(np.float32)
        # Ensure read-only immutability
        v.flags.writeable = False
        return cast(np.ndarray, v)

    @model_validator(mode="after")
    def validate_batch_invariants(self) -> EmbeddingBatch:
        # 1. Enforce uniqueness of chunk_ids
        seen: set[str] = set()
        for cid in self.chunk_ids:
            if cid in seen:
                raise DuplicateChunkIdError(
                    f"Duplicate chunk_id rejected in EmbeddingBatch: '{cid}'"
                )
            seen.add(cid)

        # 2. Enforce vector matrix shape and dimension alignment
        n_chunks = len(self.chunk_ids)
        if self.vectors.ndim != 2:
            raise DimensionMismatchError(
                f"EmbeddingBatch vectors must be a 2D matrix, got ndim={self.vectors.ndim}."
            )
        if self.vectors.shape[0] != n_chunks:
            raise DimensionMismatchError(
                f"EmbeddingBatch row count ({self.vectors.shape[0]}) does not match "
                f"chunk_ids count ({n_chunks})."
            )
        if n_chunks > 0 and self.vectors.shape[1] != self.dimension:
            raise DimensionMismatchError(
                f"EmbeddingBatch column dimension ({self.vectors.shape[1]}) does not match "
                f"expected dimension ({self.dimension})."
            )

        # 3. Normalization invariant check
        if self.normalized and n_chunks > 0:
            norms = np.linalg.norm(self.vectors, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-3):
                raise DimensionMismatchError(
                    "EmbeddingBatch declared normalized=True but vector L2 norms deviate from 1.0."
                )

        return self

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def get_vector(self, chunk_id: str) -> np.ndarray:
        """Retrieve the embedding vector corresponding to a specific chunk_id."""
        try:
            idx = self.chunk_ids.index(chunk_id)
        except ValueError:
            raise KeyError(f"chunk_id '{chunk_id}' not found in EmbeddingBatch.") from None
        return cast(np.ndarray, self.vectors[idx])


class QueryEmbedding(BaseDomainModel):
    """Immutable envelope containing a single query embedding vector and provenance."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    query_text: str = Field(
        min_length=1,
        description="Query text string that was embedded.",
    )
    vector: np.ndarray = Field(
        description="1D NumPy float32 vector of shape (dimension,).",
    )
    dimension: int = Field(
        default=768,
        ge=1,
        description="Vector embedding dimensionality (768 for MedCPT).",
    )
    model_id: str = Field(
        description="Source model identifier used to produce this embedding.",
    )
    model_revision: str = Field(
        description="Exact model revision used to produce this embedding.",
    )
    config_fingerprint: str = Field(
        description="16-character semantic configuration fingerprint.",
    )
    normalized: bool = Field(
        description="True if vector is an L2-normalized unit vector.",
    )
    device: str = Field(
        default="cpu",
        description="Hardware execution device runtime provenance.",
    )

    @field_validator("vector", mode="before")
    @classmethod
    def validate_and_freeze_vector(cls, v: Any) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            v = np.asarray(v, dtype=np.float32)
        else:
            if v.dtype != np.float32:
                v = v.astype(np.float32)
        v.flags.writeable = False
        return cast(np.ndarray, v)

    @model_validator(mode="after")
    def validate_query_invariants(self) -> QueryEmbedding:
        if self.vector.ndim != 1:
            raise DimensionMismatchError(
                f"QueryEmbedding vector must be 1D, got ndim={self.vector.ndim}."
            )
        if self.vector.shape[0] != self.dimension:
            raise DimensionMismatchError(
                f"QueryEmbedding vector dimension ({self.vector.shape[0]}) does not match "
                f"expected dimension ({self.dimension})."
            )
        if self.normalized:
            norm = float(np.linalg.norm(self.vector))
            if not np.isclose(norm, 1.0, atol=1e-3):
                raise DimensionMismatchError(
                    f"QueryEmbedding declared normalized=True but L2 norm ({norm}) "
                    "deviates from 1.0."
                )
        return self
