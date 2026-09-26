"""Exception hierarchy for the biomedical embeddings layer."""


class EmbeddingError(Exception):
    """Base exception for all embedding-layer errors."""


class ModelLoadError(EmbeddingError):
    """Raised when an embedding model or tokenizer fails to load."""


class TokenizerError(EmbeddingError):
    """Raised when tokenization fails."""


class InferenceError(EmbeddingError):
    """Raised when tensor inference fails."""


class InvalidEmbeddingConfigurationError(EmbeddingError):
    """Raised when EmbeddingConfig violates invariant constraints."""


class DimensionMismatchError(EmbeddingError):
    """Raised when generated embedding dimension differs from expected contract."""


class DuplicateChunkIdError(EmbeddingError):
    """Raised when duplicate chunk IDs are passed for embedding."""
