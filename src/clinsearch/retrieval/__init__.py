"""Biomedical retrieval, fusion, and candidate orchestration layer."""

from clinsearch.retrieval.exceptions import (
    ChunkResolutionError,
    IncompatibleQueryError,
    InvalidRetrievalConfigurationError,
    RetrievalError,
)
from clinsearch.retrieval.fusion import fuse_candidates, unify_candidates
from clinsearch.retrieval.models import (
    FusedCandidate,
    FusionStrategy,
    RerankedCandidate,
    RetrievalConfig,
    RetrievalResult,
    UnifiedCandidate,
)
from clinsearch.retrieval.persistent_resolver import PersistentChunkResolver
from clinsearch.retrieval.pipeline import RetrievalPipeline
from clinsearch.retrieval.protocols import ChunkRecord, ChunkResolverProtocol
from clinsearch.retrieval.resolver import InMemoryChunkResolver

__all__ = [
    "ChunkRecord",
    "ChunkResolutionError",
    "ChunkResolverProtocol",
    "FusedCandidate",
    "FusionStrategy",
    "InMemoryChunkResolver",
    "IncompatibleQueryError",
    "InvalidRetrievalConfigurationError",
    "PersistentChunkResolver",
    "RerankedCandidate",
    "RetrievalConfig",
    "RetrievalError",
    "RetrievalPipeline",
    "RetrievalResult",
    "UnifiedCandidate",
    "fuse_candidates",
    "unify_candidates",
]
