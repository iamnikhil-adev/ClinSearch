"""Exception hierarchy for the biomedical document chunking layer."""


class ChunkingError(Exception):
    """Base exception for all chunking-layer errors."""


class InvalidChunkConfigurationError(ChunkingError):
    """Raised when ChunkingConfig violates invariant constraints."""
