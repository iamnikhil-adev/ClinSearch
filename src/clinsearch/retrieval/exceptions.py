"""Exception hierarchy for the retrieval layer."""

from __future__ import annotations


class RetrievalError(Exception):
    """Base exception for all retrieval-layer errors."""


class IncompatibleQueryError(RetrievalError):
    """Raised when QueryEmbedding violates provenance or dimension invariants."""


class ChunkResolutionError(RetrievalError):
    """Raised when a candidate chunk_id cannot be resolved to its document_id or text."""


class InvalidRetrievalConfigurationError(RetrievalError):
    """Raised when RetrievalConfig parameters violate domain invariants."""
