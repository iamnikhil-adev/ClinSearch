"""Domain models and data envelopes for retrieval evaluation."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from clinsearch.data.models.supporting import BaseDomainModel
from clinsearch.evaluation.exceptions import InvalidQrelsError
from clinsearch.retrieval.models import RetrievalResult


class QrelItem(BaseDomainModel):
    """Single relevance judgment between a query and a target document or chunk."""

    query_id: str = Field(min_length=1, description="Benchmark query identifier.")
    target_id: str = Field(min_length=1, description="Target document_id or chunk_id.")
    relevance: int = Field(
        ge=0, description="Relevance score: 0 (non-relevant), 1 (relevant), 2 (highly relevant)."
    )


class QrelsDataset(BaseDomainModel):
    """Collection of ground-truth relevance judgments with strict uniqueness validation."""

    dataset_id: str = Field(min_length=1, description="Benchmark dataset name or identifier.")
    version: str = Field(default="1.0.0", description="Dataset schema/content version.")
    qrels: tuple[QrelItem, ...] = Field(default=(), description="Relevance judgment records.")
    judgment_level: Literal["document", "chunk"] = Field(
        default="document", description="Whether targets correspond to document_ids or chunk_ids."
    )

    @field_validator("qrels", mode="before")
    @classmethod
    def coerce_qrels_tuple(cls, v: Any) -> tuple[Any, ...]:
        if v is None:
            return ()
        if isinstance(v, (list, tuple)):
            return tuple(v)
        return (v,)

    @model_validator(mode="after")
    def validate_unique_judgments(self) -> QrelsDataset:
        """Reject duplicate (query_id, target_id) pairs as invalid qrels data."""
        seen: set[tuple[str, str]] = set()
        for item in self.qrels:
            pair = (item.query_id, item.target_id)
            if pair in seen:
                raise InvalidQrelsError(
                    f"Duplicate relevance judgment for query_id='{item.query_id}' "
                    f"and target_id='{item.target_id}'."
                )
            seen.add(pair)
        return self

    def get_query_qrels(self) -> dict[str, dict[str, int]]:
        """Return a nested mapping: query_id -> {target_id: relevance}."""
        mapping: dict[str, dict[str, int]] = {}
        for item in self.qrels:
            mapping.setdefault(item.query_id, {})[item.target_id] = item.relevance
        return mapping


class RetrievalRun(BaseDomainModel):
    """Collection of retrieval outputs across a benchmark query set."""

    run_id: str = Field(min_length=1, description="Identifier for this retrieval run.")
    dataset_id: str = Field(min_length=1, description="Target benchmark dataset evaluated.")
    results: tuple[RetrievalResult, ...] = Field(
        default=(), description="Per-query retrieval results."
    )

    @field_validator("results", mode="before")
    @classmethod
    def coerce_results_tuple(cls, v: Any) -> tuple[Any, ...]:
        if v is None:
            return ()
        if isinstance(v, (list, tuple)):
            return tuple(v)
        return (v,)


class EvaluationReport(BaseDomainModel):
    """Comprehensive evaluation report containing aggregate and per-query metrics."""

    report_id: str
    run_id: str
    dataset_id: str
    dataset_version: str
    judgment_level: str
    projection_mode: Literal["chunk", "document"]
    metrics: dict[str, float] = Field(default_factory=dict)
    per_query_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
