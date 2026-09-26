"""Biomedical document and query embeddings package."""

from clinsearch.data.embeddings.exceptions import (
    DimensionMismatchError,
    DuplicateChunkIdError,
    EmbeddingError,
    InferenceError,
    InvalidEmbeddingConfigurationError,
    ModelLoadError,
    TokenizerError,
)
from clinsearch.data.embeddings.medcpt import MedCPTEmbedder
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig, QueryEmbedding
from clinsearch.data.embeddings.protocols import EmbeddingProviderProtocol
from clinsearch.data.embeddings.service import EmbeddingService

__all__ = [
    "DimensionMismatchError",
    "DuplicateChunkIdError",
    "EmbeddingBatch",
    "EmbeddingConfig",
    "EmbeddingError",
    "EmbeddingProviderProtocol",
    "EmbeddingService",
    "InferenceError",
    "InvalidEmbeddingConfigurationError",
    "MedCPTEmbedder",
    "ModelLoadError",
    "QueryEmbedding",
    "TokenizerError",
]
