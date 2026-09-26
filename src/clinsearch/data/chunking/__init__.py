"""Biomedical document chunking package — deterministic retrieval-ready chunking."""

from clinsearch.data.chunking.chunker import BiomedicalChunker
from clinsearch.data.chunking.exceptions import (
    ChunkingError,
    InvalidChunkConfigurationError,
)
from clinsearch.data.chunking.models import (
    ChunkingConfig,
    ChunkMetadata,
    DocumentChunk,
    SourceSpan,
    TitleContextStrategy,
)

__all__ = [
    "BiomedicalChunker",
    "ChunkMetadata",
    "ChunkingConfig",
    "ChunkingError",
    "DocumentChunk",
    "InvalidChunkConfigurationError",
    "SourceSpan",
    "TitleContextStrategy",
]
