"""Exception hierarchy for the reranking layer."""

from __future__ import annotations


class RerankingError(Exception):
    """Base exception for all reranking-layer errors."""


class ModelLoadError(RerankingError):
    """Raised when the cross-encoder model or tokenizer fails to load."""


class InferenceError(RerankingError):
    """Raised when cross-encoder forward pass fails."""
