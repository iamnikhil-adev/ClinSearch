"""Exception hierarchy for the evaluation layer."""

from __future__ import annotations


class EvaluationError(Exception):
    """Base exception for all evaluation-layer errors."""


class InvalidQrelsError(EvaluationError):
    """Raised when relevance judgments dataset violates integrity constraints."""


class MetricComputationError(EvaluationError):
    """Raised when metric computation encounters inconsistent or invalid inputs."""
