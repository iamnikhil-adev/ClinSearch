"""Domain models and data envelopes for end-to-end RAG evaluation."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, field_validator

from clinsearch.data.models.supporting import BaseDomainModel
from clinsearch.generation.models import RagResponse


class ClaimGroundingJudgment(BaseDomainModel):
    """Benchmark ground-truth annotation for a factual claim and its supporting chunks."""

    claim_text: str = Field(description="Normalized factual claim assertion.")
    supporting_chunk_ids: tuple[str, ...] = Field(
        default=(),
        description="Stable M2.2 chunk identifiers containing verifiable support.",
    )
    is_supported: bool = Field(
        default=True,
        description="True if the claim is validly supported by the literature.",
    )

    @field_validator("supporting_chunk_ids", mode="before")
    @classmethod
    def coerce_supporting_chunks(cls, v: Any) -> tuple[str, ...]:
        if v is None:
            return ()
        return tuple(v) if isinstance(v, (list, tuple)) else (str(v),)


class RagEvalItem(BaseDomainModel):
    """Single benchmark evaluation record with expected evidence and reference answer."""

    query_id: str = Field(min_length=1, description="Unique benchmark query identifier.")
    question: str = Field(min_length=1, description="Biomedical question text.")
    expected_document_ids: tuple[str, ...] = Field(
        default=(),
        description="Stable document IDs (e.g. PMIDs) expected to support the answer.",
    )
    reference_answer: str = Field(
        description="Gold standard reference synthesis or abstention rationale.",
    )
    should_abstain: bool = Field(
        default=False,
        description="True if this query lacks literature support or should trigger abstention.",
    )
    clinical_category: Literal[
        "answerable",
        "insufficient_evidence",
        "unsupported_clinical_request",
        "conflicting_evidence",
    ] = Field(
        default="answerable",
        description="Benchmark classification category.",
    )
    gold_claim_judgments: tuple[ClaimGroundingJudgment, ...] = Field(
        default=(),
        description="Sequence of gold-standard claim-to-chunk grounding judgments.",
    )

    @field_validator("expected_document_ids", mode="before")
    @classmethod
    def coerce_expected_docs(cls, v: Any) -> tuple[str, ...]:
        if v is None:
            return ()
        return tuple(v) if isinstance(v, (list, tuple)) else (str(v),)

    @field_validator("gold_claim_judgments", mode="before")
    @classmethod
    def coerce_gold_claims(cls, v: Any) -> tuple[ClaimGroundingJudgment, ...]:
        if v is None:
            return ()
        return tuple(v) if isinstance(v, (list, tuple)) else (v,)


class RagEvalDataset(BaseDomainModel):
    """Curated collection of biomedical RAG evaluation items."""

    dataset_id: str = Field(min_length=1, description="Dataset identifier.")
    version: str = Field(default="1.0.0", description="Dataset schema and content version.")
    items: tuple[RagEvalItem, ...] = Field(
        default=(),
        description="Sequence of benchmark evaluation items.",
    )

    @field_validator("items", mode="before")
    @classmethod
    def coerce_items_tuple(cls, v: Any) -> tuple[RagEvalItem, ...]:
        if v is None:
            return ()
        return tuple(v) if isinstance(v, (list, tuple)) else (v,)


class RagRun(BaseDomainModel):
    """Collection of RAG responses across an evaluation dataset."""

    run_id: str = Field(min_length=1, description="Run identifier.")
    dataset_id: str = Field(min_length=1, description="Benchmark dataset evaluated.")
    responses: tuple[RagResponse, ...] = Field(
        default=(),
        description="Responses produced by RagPipeline for each benchmark query.",
    )

    @field_validator("responses", mode="before")
    @classmethod
    def coerce_responses_tuple(cls, v: Any) -> tuple[RagResponse, ...]:
        if v is None:
            return ()
        return tuple(v) if isinstance(v, (list, tuple)) else (v,)


class RagEvaluationReport(BaseDomainModel):
    """Comprehensive evaluation report detailing aggregate and per-query RAG metrics."""

    report_id: str = Field(description="Unique report identifier.")
    run_id: str = Field(description="Evaluated run identifier.")
    dataset_id: str = Field(description="Evaluated dataset identifier.")
    dataset_version: str = Field(description="Evaluated dataset version.")
    metrics: dict[str, float | None] = Field(
        default_factory=dict,
        description="Macro-averaged aggregate metrics across all queries.",
    )
    per_query_metrics: dict[str, dict[str, float | None]] = Field(
        default_factory=dict,
        description="Per-query metric scores.",
    )
    provenance: dict[str, Any] = Field(
        default_factory=dict,
        description="Evaluation execution provenance.",
    )
    created_at: datetime
