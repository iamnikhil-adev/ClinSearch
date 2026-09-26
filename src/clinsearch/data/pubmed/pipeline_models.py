"""Typed request, diagnostic, and audit models for the PubMed ingestion pipeline."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from clinsearch.data.models import BiomedicalDocument
from clinsearch.data.pubmed.batch import DEFAULT_BATCH_SIZE, MAX_BATCH_SIZE


class IngestionParameters(BaseModel):
    """Strongly typed immutable representation of ingestion request parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["query", "pmids"] = Field(description="Ingestion execution mode.")
    query: str | None = Field(default=None, description="Search query string if query mode.")
    max_results: int | None = Field(
        default=None, description="Maximum requested results if query mode."
    )
    batch_size: int = Field(description="Batch chunking size.")
    save_raw: bool = Field(description="Whether raw XML payloads were configured for persistence.")
    stop_on_error: bool = Field(description="Whether pipeline was configured to fail fast.")


class QueryIngestionRequest(BaseModel):
    """Specification for query-driven PubMed literature ingestion."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, description="NCBI search query string.")
    max_results: int = Field(
        default=100, ge=1, le=10000, description="Maximum search results to retrieve."
    )
    batch_size: int = Field(
        default=DEFAULT_BATCH_SIZE,
        ge=1,
        le=MAX_BATCH_SIZE,
        description="Chunk size for EFetch batch requests.",
    )
    save_raw: bool = Field(
        default=True, description="Whether to persist raw XML via RawPubMedStore."
    )
    stop_on_error: bool = Field(
        default=False, description="Abort pipeline immediately upon batch fetch failure."
    )


class PmidIngestionRequest(BaseModel):
    """Specification for explicit PMID list ingestion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pmids: tuple[str, ...] = Field(
        min_length=1, description="Sequence of target PubMed IDs to fetch and ingest."
    )
    batch_size: int = Field(
        default=DEFAULT_BATCH_SIZE,
        ge=1,
        le=MAX_BATCH_SIZE,
        description="Chunk size for EFetch batch requests.",
    )
    save_raw: bool = Field(
        default=True, description="Whether to persist raw XML via RawPubMedStore."
    )
    stop_on_error: bool = Field(
        default=False, description="Abort pipeline immediately upon batch fetch failure."
    )


class RecordFailure(BaseModel):
    """Diagnostic details for an individual unparseable or missing PubMed record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pmid: str | None = Field(default=None, description="Target record PMID if identified.")
    reason: str = Field(description="Safe, concise description of the failure reason.")
    batch_index: int = Field(ge=0, description="Zero-based batch index where failure occurred.")


class BatchFailure(BaseModel):
    """Diagnostic details for an entire batch that failed processing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_index: int = Field(ge=0, description="Zero-based batch index.")
    pmids: tuple[str, ...] = Field(description="Sequence of PMIDs included in the failed batch.")
    reason: str = Field(description="Safe, concise failure description.")
    error_type: Literal["network_error", "raw_store_error", "malformed_xml"] = Field(
        description="Category of batch-level failure."
    )


class BatchIngestionSummary(BaseModel):
    """Telemetry for a successfully processed EFetch batch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_index: int = Field(ge=0, description="Zero-based batch index.")
    requested_count: int = Field(ge=0, description="Number of PMIDs requested in this batch.")
    raw_payload_hash: str = Field(description="SHA-256 digest of the raw wire XML bytes.")
    raw_file_path: Path | None = Field(
        default=None, description="Filesystem path where raw XML was persisted."
    )
    parsed_count: int = Field(
        ge=0, description="Number of successfully parsed BiomedicalDocuments in batch."
    )
    failed_count: int = Field(
        ge=0, description="Number of records in batch that failed parsing or were missing."
    )
    duration_seconds: float = Field(ge=0.0, description="Processing latency for this batch.")


class IngestionResult(BaseModel):
    """Comprehensive, immutable audit result of a pipeline execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(description="Unique UUID execution identifier for this pipeline run.")
    started_at: datetime = Field(description="UTC timestamp when pipeline started.")
    completed_at: datetime = Field(description="UTC timestamp when pipeline finished.")
    duration_seconds: float = Field(ge=0.0, description="Total pipeline execution duration.")
    parameters: IngestionParameters = Field(
        description="Strongly typed immutable request parameters."
    )
    requested_pmids: tuple[str, ...] = Field(
        description="Deduplicated, normalized sequence of requested PMIDs."
    )
    documents: tuple[BiomedicalDocument, ...] = Field(
        default=(), description="Successfully parsed canonical documents."
    )
    total_requested_count: int = Field(
        ge=0, description="Total raw count of requested PMIDs prior to deduplication."
    )
    unique_requested_count: int = Field(
        ge=0, description="Count of unique PMIDs submitted for retrieval."
    )
    saved_raw_files: tuple[Path, ...] = Field(
        default=(), description="Tuple of content-addressed paths to persisted raw XML files."
    )
    batch_summaries: tuple[BatchIngestionSummary, ...] = Field(
        default=(), description="Telemetry summaries for each processed batch."
    )
    failed_records: tuple[RecordFailure, ...] = Field(
        default=(),
        description="Individual records that failed parsing or were missing from responses.",
    )
    failed_batches: tuple[BatchFailure, ...] = Field(
        default=(), description="Batches that failed network, store, or XML parsing."
    )
    search_total_count: int | None = Field(
        default=None, description="Total matching result count reported by NCBI ESearch."
    )

    @property
    def is_complete_success(self) -> bool:
        """True if all requested unique PMIDs yielded valid documents without failures."""
        return (
            len(self.documents) == self.unique_requested_count
            and not self.failed_records
            and not self.failed_batches
        )

    @property
    def is_partial_success(self) -> bool:
        """True if at least one document succeeded, but some records or batches failed."""
        return len(self.documents) > 0 and (bool(self.failed_records) or bool(self.failed_batches))

    def to_manifest_dict(self) -> dict[str, Any]:
        """Generate a metadata-only audit manifest for experiment reproducibility.

        Does NOT dump full BiomedicalDocument bodies (abstracts, titles, authors).
        """
        return {
            "run_id": self.run_id,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "duration_seconds": self.duration_seconds,
            "parameters": self.parameters.model_dump(),
            "counts": {
                "total_requested": self.total_requested_count,
                "unique_requested": self.unique_requested_count,
                "ingested_documents": len(self.documents),
                "failed_records": len(self.failed_records),
                "failed_batches": len(self.failed_batches),
            },
            "ingested_document_ids": [d.document_id for d in self.documents],
            "raw_payloads": [
                {
                    "batch_index": s.batch_index,
                    "sha256": s.raw_payload_hash,
                    "path": str(s.raw_file_path) if s.raw_file_path else None,
                    "parsed_count": s.parsed_count,
                    "failed_count": s.failed_count,
                }
                for s in self.batch_summaries
            ],
            "failed_records": [f.model_dump() for f in self.failed_records],
            "failed_batches": [b.model_dump() for b in self.failed_batches],
            "is_complete_success": self.is_complete_success,
            "is_partial_success": self.is_partial_success,
        }
