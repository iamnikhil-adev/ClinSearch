"""Typed request and response models for ClinSearch REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from clinsearch.retrieval.models import RetrievalResult


class HealthResponse(BaseModel):
    """Health status and runtime configuration summary."""

    model_config = ConfigDict(frozen=True)

    status: str = Field(default="healthy", description="Application health status.")
    version: str = Field(..., description="ClinSearch application version.")
    index_id: str = Field(..., description="Active verified index identifier.")
    device: str = Field(..., description="Authoritative execution device (cpu or cuda).")


class SearchApiRequest(BaseModel):
    """Input payload for multi-stage hybrid search."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(..., min_length=1, max_length=1000, description="Biomedical search query.")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of results to retrieve.")


class SearchApiResponse(RetrievalResult):
    """Retrieval result enriched with the passage text of every returned candidate.

    The core RetrievalResult carries only chunk identifiers and scores; API clients such as
    the dashboard also need the passage text to display results.
    """

    passages: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of candidate chunk_id to its passage text.",
    )


class AskApiRequest(BaseModel):
    """Input payload for evidence-grounded biomedical QA."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(..., min_length=1, description="Clinical or biomedical question.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of evidence chunks to retrieve.")
    mode: Literal["real", "mock"] = Field(
        default="real",
        description="Generation execution mode (real transformer or offline mock).",
    )


class ErrorResponse(BaseModel):
    """Sanitized structured error response."""

    model_config = ConfigDict(frozen=True)

    detail: str = Field(..., description="Sanitized human-readable error description.")
    error_type: str = Field(..., description="Machine-readable error classification.")
