"""Unit tests for ingest_to_corpus helper and CorpusIngestionResult."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from clinsearch.data.corpus.ingest import CorpusIngestionResult, ingest_to_corpus
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.models import (
    AbstractSection,
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)
from clinsearch.data.pubmed.pipeline_models import (
    IngestionParameters,
    IngestionResult,
    PmidIngestionRequest,
    QueryIngestionRequest,
)

_FIXED_INGESTED_AT = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


def _make_sample_doc(doc_id: str, pmid: str, title: str) -> BiomedicalDocument:
    return BiomedicalDocument(
        document_id=doc_id,
        identifiers=DocumentIdentifiers(pmid=pmid),
        title=title,
        abstract=(AbstractSection(label="OBJECTIVE", text="Study objective text."),),
        publication_date=PublicationDate(year=2023),
        provenance=Provenance(
            source="pubmed",
            schema_version="1.0.0",
            ingested_at=_FIXED_INGESTED_AT,
        ),
    )


class TestCorpusIngest:
    """Test suite for ingest_to_corpus workflow."""

    def test_ingest_by_query_success(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        doc1 = _make_sample_doc("doc_1", "12345671", "COVID-19 Treatment Trial")
        doc2 = _make_sample_doc("doc_2", "12345672", "Antiviral Trial")

        mock_pipeline = MagicMock()
        mock_result = IngestionResult(
            run_id="run_query_001",
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            duration_seconds=0.45,
            parameters=IngestionParameters(
                mode="query",
                query="covid antiviral",
                batch_size=10,
                save_raw=False,
                stop_on_error=False,
            ),
            requested_pmids=("12345671", "12345672"),
            documents=(doc1, doc2),
            total_requested_count=2,
            unique_requested_count=2,
        )
        mock_pipeline.ingest_by_query.return_value = mock_result

        req = QueryIngestionRequest(query="covid antiviral", max_results=2)
        res = ingest_to_corpus(pipeline=mock_pipeline, corpus=corpus, request=req)

        assert isinstance(res, CorpusIngestionResult)
        assert res.run_id == "run_query_001"
        assert res.ingested_count == 2
        assert res.added_count == 2
        assert res.duplicate_count == 0
        assert res.snapshot_id is None
        assert len(corpus) == 2
        assert "doc_1" in corpus
        assert "doc_2" in corpus

    def test_ingest_by_pmid_with_snapshot(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        doc1 = _make_sample_doc("doc_10", "99900010", "Cardiology Trial")

        mock_pipeline = MagicMock()
        mock_result = IngestionResult(
            run_id="run_pmid_001",
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            duration_seconds=0.25,
            parameters=IngestionParameters(
                mode="pmids",
                batch_size=10,
                save_raw=False,
                stop_on_error=False,
            ),
            requested_pmids=("99900010",),
            documents=(doc1,),
            total_requested_count=1,
            unique_requested_count=1,
        )
        mock_pipeline.ingest_by_pmids.return_value = mock_result

        req = PmidIngestionRequest(pmids=("99900010",))
        res = ingest_to_corpus(
            pipeline=mock_pipeline,
            corpus=corpus,
            request=req,
            snapshot_id="snap_cardio_v1",
        )

        assert res.snapshot_id == "snap_cardio_v1"
        assert res.snapshot_digest is not None
        assert res.added_count == 1

        # Verify snapshot exists and is loadable
        manifest = corpus.get_snapshot("snap_cardio_v1")
        assert manifest.snapshot_id == "snap_cardio_v1"
        assert manifest.total_documents == 1
        assert manifest.documents[0].document_id == "doc_10"

    def test_ingest_duplicate_documents_skipped_idempotently(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        doc1 = _make_sample_doc("doc_1", "12345671", "COVID-19 Treatment Trial")
        corpus.add(doc1)

        mock_pipeline = MagicMock()
        mock_result = IngestionResult(
            run_id="run_query_dup",
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            duration_seconds=0.1,
            parameters=IngestionParameters(
                mode="query",
                query="covid",
                batch_size=10,
                save_raw=False,
                stop_on_error=False,
            ),
            requested_pmids=("12345671",),
            documents=(doc1,),
            total_requested_count=1,
            unique_requested_count=1,
        )
        mock_pipeline.ingest_by_query.return_value = mock_result

        req = QueryIngestionRequest(query="covid", max_results=1)
        res = ingest_to_corpus(pipeline=mock_pipeline, corpus=corpus, request=req)

        assert res.added_count == 0
        assert res.duplicate_count == 1
        assert res.ingested_count == 1
        assert len(corpus) == 1

    def test_unsupported_request_type_raises(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        mock_pipeline = MagicMock()

        with pytest.raises(TypeError, match="Unsupported ingestion request type"):
            ingest_to_corpus(pipeline=mock_pipeline, corpus=corpus, request="invalid_request")  # type: ignore[arg-type]
