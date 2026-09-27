"""Helper for ingesting literature from PubMed into canonical DocumentCorpus."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from pydantic import Field

from clinsearch.data.models.supporting import BaseDomainModel
from clinsearch.data.pubmed.pipeline_models import (
    PmidIngestionRequest,
    QueryIngestionRequest,
)

if TYPE_CHECKING:
    from clinsearch.data.corpus.repository import DocumentCorpus
    from clinsearch.data.pubmed.pipeline import PubMedIngestionPipeline


class CorpusIngestionResult(BaseDomainModel):
    """Immutable audit summary for literature ingestion into DocumentCorpus."""

    run_id: str = Field(description="Unique pipeline execution run identifier.")
    snapshot_id: str | None = Field(
        default=None, description="Snapshot ID if created upon ingestion."
    )
    snapshot_digest: str | None = Field(
        default=None, description="Snapshot digest if created upon ingestion."
    )
    ingested_count: int = Field(ge=0, description="Total documents parsed from PubMed.")
    added_count: int = Field(ge=0, description="New documents added to the corpus.")
    duplicate_count: int = Field(
        ge=0, description="Duplicate documents detected and skipped idempotently."
    )
    conflict_count: int = Field(
        ge=0, description="Documents rejected due to conflicting content hashes."
    )
    failed_record_count: int = Field(ge=0, description="Records that failed during EFetch parsing.")
    failed_batch_count: int = Field(ge=0, description="Batches that failed during retrieval.")
    duration_seconds: float = Field(ge=0.0, description="Total ingestion wall-clock duration.")


def ingest_to_corpus(
    pipeline: PubMedIngestionPipeline,
    corpus: DocumentCorpus,
    request: QueryIngestionRequest | PmidIngestionRequest,
    snapshot_id: str | None = None,
) -> CorpusIngestionResult:
    """Execute PubMed ingestion and store resulting documents in DocumentCorpus.

    Parameters
    ----------
    pipeline : PubMedIngestionPipeline
        Initialized PubMed ingestion pipeline.
    corpus : DocumentCorpus
        Persistent document corpus repository.
    request : QueryIngestionRequest | PmidIngestionRequest
        Typed query or PMID sequence request specification.
    snapshot_id : str | None, default=None
        Optional snapshot identifier to create an immutable snapshot immediately.

    Returns
    -------
    CorpusIngestionResult
        Aggregated ingestion and storage outcome counts.
    """
    start_time = time.perf_counter()

    if isinstance(request, QueryIngestionRequest):
        ingest_result = pipeline.ingest_by_query(request)
    elif isinstance(request, PmidIngestionRequest):
        ingest_result = pipeline.ingest_by_pmids(request)
    else:
        raise TypeError(f"Unsupported ingestion request type: {type(request)}")

    batch_result = corpus.add_batch(ingest_result.documents, exist_ok=True)

    snap_id: str | None = None
    snap_digest: str | None = None

    if snapshot_id is not None:
        manifest = corpus.create_snapshot(snapshot_id=snapshot_id)
        snap_id = manifest.snapshot_id
        snap_digest = manifest.snapshot_digest

    duration = time.perf_counter() - start_time

    return CorpusIngestionResult(
        run_id=ingest_result.run_id,
        snapshot_id=snap_id,
        snapshot_digest=snap_digest,
        ingested_count=len(ingest_result.documents),
        added_count=len(batch_result.added),
        duplicate_count=len(batch_result.duplicates),
        conflict_count=len(batch_result.conflicts),
        failed_record_count=len(ingest_result.failed_records),
        failed_batch_count=len(ingest_result.failed_batches),
        duration_seconds=duration,
    )
