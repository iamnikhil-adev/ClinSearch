"""PubMed literature ingestion pipeline orchestrating search, retrieval, archival, and parsing."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clinsearch.data.models import BiomedicalDocument
from clinsearch.data.pubmed.batch import chunk_pmids, normalize_pmid
from clinsearch.data.pubmed.client import PubMedClient
from clinsearch.data.pubmed.config import PubMedConfig
from clinsearch.data.pubmed.exceptions import (
    PubMedError,
    PubMedParseError,
    PubMedPipelineError,
)
from clinsearch.data.pubmed.parser import PubMedArticleParser
from clinsearch.data.pubmed.pipeline_models import (
    BatchFailure,
    BatchIngestionSummary,
    IngestionParameters,
    IngestionResult,
    PmidIngestionRequest,
    QueryIngestionRequest,
    RecordFailure,
)
from clinsearch.data.pubmed.raw_store import RawPubMedStore

logger = logging.getLogger(__name__)


class PubMedIngestionPipeline:
    """Orchestrator for reproducible PubMed literature ingestion workflows.

    Coordinates search, deterministic batch chunking, network retrieval,
    content-addressed raw XML archival, and fault-tolerant article parsing
    into canonical BiomedicalDocument domain models.
    """

    def __init__(
        self,
        client: PubMedClient | None = None,
        store: RawPubMedStore | None = None,
        parser: PubMedArticleParser | None = None,
        config: PubMedConfig | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            effective_config = config or PubMedConfig()  # type: ignore[call-arg]
            self._client = PubMedClient(effective_config)
        self._store = store or RawPubMedStore(base_dir=Path("data/raw/pubmed"))
        self._parser = parser or PubMedArticleParser()

    @property
    def client(self) -> PubMedClient:
        """Return the underlying PubMed network client."""
        return self._client

    @property
    def store(self) -> RawPubMedStore:
        """Return the raw payload content-addressed store."""
        return self._store

    @property
    def parser(self) -> PubMedArticleParser:
        """Return the article XML parser."""
        return self._parser

    def ingest_by_query(self, request: QueryIngestionRequest) -> IngestionResult:
        """Discover and ingest PubMed documents matching an NCBI query string.

        Parameters
        ----------
        request : QueryIngestionRequest
            Search query and ingestion parameters.

        Returns
        -------
        IngestionResult
            Comprehensive immutable execution result and audit metadata.

        Raises
        ------
        PubMedPipelineError
            If search fails or pipeline aborts due to stop_on_error=True.
        """
        logger.info(
            "Starting query ingestion: query='%s', max_results=%d, batch_size=%d",
            request.query,
            request.max_results,
            request.batch_size,
        )

        try:
            search_result = self._client.search(
                query=request.query,
                retmax=request.max_results,
            )
        except PubMedError as exc:
            logger.error("Search failed for query '%s': %s", request.query, exc)
            raise PubMedPipelineError(f"Search failed for query '{request.query}': {exc}") from exc

        params = IngestionParameters(
            mode="query",
            query=request.query,
            max_results=request.max_results,
            batch_size=request.batch_size,
            save_raw=request.save_raw,
            stop_on_error=request.stop_on_error,
        )

        return self._execute_ingestion(
            raw_pmids=search_result.id_list,
            params=params,
            search_total_count=search_result.count,
        )

    def ingest_by_pmids(self, request: PmidIngestionRequest) -> IngestionResult:
        """Ingest biomedical documents for an explicit list of PubMed IDs.

        Parameters
        ----------
        request : PmidIngestionRequest
            Target PMIDs and batching configuration.

        Returns
        -------
        IngestionResult
            Comprehensive immutable execution result and audit metadata.

        Raises
        ------
        PubMedPipelineError
            If pipeline aborts due to stop_on_error=True.
        """
        logger.info(
            "Starting PMID list ingestion: requested_count=%d, batch_size=%d",
            len(request.pmids),
            request.batch_size,
        )

        params = IngestionParameters(
            mode="pmids",
            batch_size=request.batch_size,
            save_raw=request.save_raw,
            stop_on_error=request.stop_on_error,
        )

        return self._execute_ingestion(
            raw_pmids=request.pmids,
            params=params,
            search_total_count=None,
        )

    def _execute_ingestion(
        self,
        raw_pmids: Sequence[Any],
        params: IngestionParameters,
        search_total_count: int | None,
    ) -> IngestionResult:
        start_time = time.perf_counter()
        started_at = datetime.now(UTC)

        # 1. Normalize and deduplicate PMIDs preserving first-seen order
        seen_input_pmids: set[str] = set()
        unique_pmids: list[str] = []
        for p in raw_pmids:
            try:
                norm = normalize_pmid(p)
            except ValueError as exc:
                logger.warning("Skipping invalid PMID '%s': %s", p, exc)
                continue
            if norm not in seen_input_pmids:
                seen_input_pmids.add(norm)
                unique_pmids.append(norm)

        total_requested = len(raw_pmids)
        unique_requested = len(unique_pmids)

        if not unique_pmids:
            completed_at = datetime.now(UTC)
            return IngestionResult(
                run_id=str(uuid.uuid4()),
                started_at=started_at,
                completed_at=completed_at,
                duration_seconds=time.perf_counter() - start_time,
                parameters=params,
                requested_pmids=(),
                documents=(),
                total_requested_count=total_requested,
                unique_requested_count=0,
                search_total_count=search_total_count,
            )

        # 2. Chunk unique PMIDs into batches
        batches = chunk_pmids(unique_pmids, batch_size=params.batch_size)

        documents: list[BiomedicalDocument] = []
        seen_doc_pmids: set[str] = set()
        saved_raw_files: list[Path] = []
        batch_summaries: list[BatchIngestionSummary] = []
        failed_records: list[RecordFailure] = []
        failed_batches: list[BatchFailure] = []

        # 3. Process batches sequentially
        for batch_idx, batch_pmids in enumerate(batches):
            batch_start = time.perf_counter()
            logger.info(
                "Processing batch %d/%d (%d PMIDs)",
                batch_idx + 1,
                len(batches),
                len(batch_pmids),
            )

            # Stage 1: Network fetch via EFetch
            try:
                raw_response = self._client.fetch_batch(batch_pmids)
            except PubMedError as exc:
                logger.error("Batch %d network fetch failed: %s", batch_idx, exc)
                batch_failure = BatchFailure(
                    batch_index=batch_idx,
                    pmids=batch_pmids,
                    reason=f"Network fetch failed: {exc}",
                    error_type="network_error",
                )
                failed_batches.append(batch_failure)
                if params.stop_on_error:
                    raise PubMedPipelineError(
                        f"Pipeline aborted on batch {batch_idx} fetch failure: {exc}"
                    ) from exc
                continue

            # Stage 2: Content-addressed raw XML archival
            raw_hash = self._store.compute_hash(raw_response.raw_content)
            raw_file_path: Path | None = None
            if params.save_raw:
                try:
                    raw_file_path = self._store.save(raw_response, exist_ok=True)
                    saved_raw_files.append(raw_file_path)
                except Exception as exc:
                    logger.error("Batch %d raw storage failed: %s", batch_idx, exc)
                    batch_failure = BatchFailure(
                        batch_index=batch_idx,
                        pmids=batch_pmids,
                        reason=f"Raw persistence failed: {exc}",
                        error_type="raw_store_error",
                    )
                    failed_batches.append(batch_failure)
                    if params.stop_on_error:
                        raise PubMedPipelineError(
                            f"Pipeline aborted on batch {batch_idx} storage failure: {exc}"
                        ) from exc
                    continue

            # Stage 3: Parse batch via PubMedArticleParser.parse_batch()
            try:
                parsed_batch = self._parser.parse_batch(raw_response)
            except PubMedParseError as exc:
                logger.error("Batch %d XML parse failed: %s", batch_idx, exc)
                batch_failure = BatchFailure(
                    batch_index=batch_idx,
                    pmids=batch_pmids,
                    reason=f"Malformed XML payload: {exc}",
                    error_type="malformed_xml",
                )
                failed_batches.append(batch_failure)
                if params.stop_on_error:
                    raise PubMedPipelineError(
                        f"Pipeline aborted on batch {batch_idx} XML parsing failure: {exc}"
                    ) from exc
                continue

            # Stage 4: Process documents & deduplicate (first instance wins)
            batch_parsed_count = 0
            batch_accounted_pmids: set[str] = set()

            for doc in parsed_batch.documents:
                doc_pmid = doc.identifiers.pmid
                if doc_pmid:
                    batch_accounted_pmids.add(doc_pmid)
                    if doc_pmid not in seen_doc_pmids:
                        seen_doc_pmids.add(doc_pmid)
                        documents.append(doc)
                        batch_parsed_count += 1
                    else:
                        logger.debug("Duplicate PMID %s skipped (first instance wins)", doc_pmid)
                else:
                    documents.append(doc)
                    batch_parsed_count += 1

            # Stage 5: Record parse failures from parser
            batch_failed_count = 0
            for f in parsed_batch.failures:
                if f.pmid:
                    batch_accounted_pmids.add(f.pmid)
                failed_records.append(
                    RecordFailure(
                        pmid=f.pmid,
                        reason=f.reason,
                        batch_index=batch_idx,
                    )
                )
                batch_failed_count += 1

            # Stage 6: Detect requested PMIDs missing from EFetch response
            for req_pmid in batch_pmids:
                if req_pmid not in batch_accounted_pmids:
                    failed_records.append(
                        RecordFailure(
                            pmid=req_pmid,
                            reason="Requested PMID not present in EFetch response payload.",
                            batch_index=batch_idx,
                        )
                    )
                    batch_failed_count += 1

            batch_duration = time.perf_counter() - batch_start
            batch_summaries.append(
                BatchIngestionSummary(
                    batch_index=batch_idx,
                    requested_count=len(batch_pmids),
                    raw_payload_hash=raw_hash,
                    raw_file_path=raw_file_path,
                    parsed_count=batch_parsed_count,
                    failed_count=batch_failed_count,
                    duration_seconds=batch_duration,
                )
            )

        completed_at = datetime.now(UTC)
        total_duration = time.perf_counter() - start_time

        logger.info(
            "Ingestion completed: run_id=%s, parsed=%d, failed_records=%d, "
            "failed_batches=%d, duration=%.2fs",
            started_at.isoformat(),
            len(documents),
            len(failed_records),
            len(failed_batches),
            total_duration,
        )

        return IngestionResult(
            run_id=str(uuid.uuid4()),
            started_at=started_at,
            completed_at=completed_at,
            duration_seconds=total_duration,
            parameters=params,
            requested_pmids=tuple(unique_pmids),
            documents=tuple(documents),
            total_requested_count=total_requested,
            unique_requested_count=unique_requested,
            saved_raw_files=tuple(saved_raw_files),
            batch_summaries=tuple(batch_summaries),
            failed_records=tuple(failed_records),
            failed_batches=tuple(failed_batches),
            search_total_count=search_total_count,
        )
