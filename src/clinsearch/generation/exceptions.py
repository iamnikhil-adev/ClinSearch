"""Exception hierarchy for the generation and RAG synthesis layer."""

from __future__ import annotations


class GenerationError(Exception):
    """Base exception for all generation and RAG synthesis errors."""


class ModelLoadError(GenerationError):
    """Raised when a generative model or tokenizer fails to load."""


class InferenceError(GenerationError):
    """Raised when model token generation or inference fails."""


class MalformedOutputError(GenerationError):
    """Raised when model output fails strict JSON parsing or schema validation."""


class CitationValidationError(GenerationError):
    """Raised when generated citations violate syntax or resolution integrity."""


class ContextOverflowError(GenerationError):
    """Raised when assembled prompt and generation budgets exceed the context limit."""


class AbstentionError(GenerationError):
    """Raised when retrieval or evidence confidence is insufficient to answer."""
