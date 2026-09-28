"""Unit tests for PubMedIngestionPipeline orchestration, error segregation, and audit telemetry."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from clinsearch.data.models import BiomedicalDocument
from clinsearch.data.pubmed.exceptions import (
    PubMedHTTPError,
    PubMedPipelineError,
)
from clinsearch.data.pubmed.models import (
    PubMedSearchResult,
    RawPubMedResponse,
)
from clinsearch.data.pubmed.parser import PubMedArticleParser
from clinsearch.data.pubmed.pipeline import PubMedIngestionPipeline
from clinsearch.data.pubmed.pipeline_models import (
    PmidIngestionRequest,
    QueryIngestionRequest,
)
from clinsearch.data.pubmed.raw_store import RawPubMedStore

FIXTURE_PATH = Path("tests/fixtures/pubmed/m1_3_smoke_test.xml")

SAMPLE_XML_1 = b"""<PubmedArticleSet>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>1001</PMID>
            <Article>
                <ArticleTitle>Article One Title</ArticleTitle>
                <Journal>
                    <Title>Journal A</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>1002</PMID>
            <Article>
                <ArticleTitle>Article Two Title</ArticleTitle>
                <Journal>
                    <Title>Journal B</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
</PubmedArticleSet>"""


SAMPLE_XML_WITH_FAILURE = b"""<PubmedArticleSet>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>2001</PMID>
            <Article>
                <ArticleTitle>Valid Article Title</ArticleTitle>
                <Journal>
                    <Title>Journal A</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>2002</PMID>
            <Article>
                <Journal>
                    <Title>Journal B</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
</PubmedArticleSet>"""


SAMPLE_XML_DUPLICATES = b"""<PubmedArticleSet>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>3001</PMID>
            <Article>
                <ArticleTitle>First Instance Title</ArticleTitle>
                <Journal>
                    <Title>Journal A</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
    <PubmedArticle>
        <MedlineCitation>
            <PMID>3001</PMID>
            <Article>
                <ArticleTitle>Second Duplicate Instance Title</ArticleTitle>
                <Journal>
                    <Title>Journal A</Title>
                    <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                </Journal>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
</PubmedArticleSet>"""


@pytest.fixture
def mock_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def pipeline(tmp_path: Path, mock_client: MagicMock) -> PubMedIngestionPipeline:
    store = RawPubMedStore(base_dir=tmp_path / "raw")
    parser = PubMedArticleParser()
    return PubMedIngestionPipeline(client=mock_client, store=store, parser=parser)


# -----------------------------------------------------------------------------
# Query Ingestion Tests
# -----------------------------------------------------------------------------


def test_ingest_by_query_success(pipeline: PubMedIngestionPipeline, mock_client: MagicMock) -> None:
    mock_client.search.return_value = PubMedSearchResult(
        count=2,
        retmax=2,
        retstart=0,
        id_list=("1001", "1002"),
    )
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )

    req = QueryIngestionRequest(query="machine learning", max_results=10)
    result = pipeline.ingest_by_query(req)

    assert result.is_complete_success is True
    assert result.is_partial_success is False
    assert len(result.documents) == 2
    assert result.documents[0].identifiers.pmid == "1001"
    assert result.documents[1].identifiers.pmid == "1002"
    assert result.total_requested_count == 2
    assert result.unique_requested_count == 2
    assert len(result.saved_raw_files) == 1
    assert result.parameters.mode == "query"
    assert result.parameters.query == "machine learning"


def test_ingest_by_query_empty_results(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.search.return_value = PubMedSearchResult(
        count=0,
        retmax=0,
        retstart=0,
        id_list=(),
    )

    req = QueryIngestionRequest(query="nonexistent term 99999")
    result = pipeline.ingest_by_query(req)

    assert result.is_complete_success is True
    assert len(result.documents) == 0
    assert result.total_requested_count == 0
    assert result.unique_requested_count == 0
    assert mock_client.fetch_batch.call_count == 0


def test_ingest_by_query_search_failure_raises_pipeline_error(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.search.side_effect = PubMedHTTPError(
        message="NCBI gateway timeout",
        status_code=504,
    )

    req = QueryIngestionRequest(query="test query")
    with pytest.raises(PubMedPipelineError, match="Search failed for query 'test query'"):
        pipeline.ingest_by_query(req)


# -----------------------------------------------------------------------------
# PMID List Ingestion & Deduplication
# -----------------------------------------------------------------------------


def test_ingest_by_pmids_success(pipeline: PubMedIngestionPipeline, mock_client: MagicMock) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )

    req = PmidIngestionRequest(pmids=("1001", "1002"))
    result = pipeline.ingest_by_pmids(req)

    assert result.is_complete_success is True
    assert len(result.documents) == 2
    assert result.parameters.mode == "pmids"


def test_ingest_by_pmids_deduplication(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )

    # Input contains duplicates and varied formatting
    req = PmidIngestionRequest(pmids=("1001", "1002", "1001", "PMID:1002", "1001"))
    result = pipeline.ingest_by_pmids(req)

    assert result.total_requested_count == 5
    assert result.unique_requested_count == 2
    assert result.requested_pmids == ("1001", "1002")
    assert mock_client.fetch_batch.call_count == 1
    mock_client.fetch_batch.assert_called_once_with(("1001", "1002"))


def test_ingest_by_pmids_batch_chunking(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    # 5 PMIDs with batch_size=2 produces 3 batches (2, 2, 1)
    pmids = ("101", "102", "103", "104", "105")

    def make_response(batch: tuple[str, ...]) -> RawPubMedResponse:
        articles = "".join(
            f"""<PubmedArticle>
                <MedlineCitation>
                    <PMID>{p}</PMID>
                    <Article>
                        <ArticleTitle>Title {p}</ArticleTitle>
                        <Journal>
                            <Title>J</Title>
                            <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
                        </Journal>
                    </Article>
                </MedlineCitation>
            </PubmedArticle>"""
            for p in batch
        )
        content = f"<PubmedArticleSet>{articles}</PubmedArticleSet>".encode()
        return RawPubMedResponse(
            raw_content=content,
            content_type="text/xml",
            response_size_bytes=len(content),
            requested_pmids=batch,
        )

    mock_client.fetch_batch.side_effect = [
        make_response(("101", "102")),
        make_response(("103", "104")),
        make_response(("105",)),
    ]

    req = PmidIngestionRequest(pmids=pmids, batch_size=2)
    result = pipeline.ingest_by_pmids(req)

    assert mock_client.fetch_batch.call_count == 3
    assert len(result.batch_summaries) == 3
    assert len(result.documents) == 5
    assert result.is_complete_success is True


# -----------------------------------------------------------------------------
# Storage & Raw Archival Tests
# -----------------------------------------------------------------------------


def test_ingest_saves_raw_xml_to_store(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )

    req = PmidIngestionRequest(pmids=("1001", "1002"), save_raw=True)
    result = pipeline.ingest_by_pmids(req)

    assert len(result.saved_raw_files) == 1
    saved_file = result.saved_raw_files[0]
    assert saved_file.exists()
    assert saved_file.read_bytes() == SAMPLE_XML_1


def test_ingest_save_raw_disabled(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )

    req = PmidIngestionRequest(pmids=("1001", "1002"), save_raw=False)
    result = pipeline.ingest_by_pmids(req)

    assert len(result.saved_raw_files) == 0
    assert result.batch_summaries[0].raw_file_path is None


def test_ingest_raw_store_failure_records_batch_failure(mock_client: MagicMock) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )
    mock_store = MagicMock(spec=RawPubMedStore)
    mock_store.compute_hash.return_value = "fakehash123"
    mock_store.save.side_effect = OSError("Disk full")

    p = PubMedIngestionPipeline(client=mock_client, store=mock_store, parser=PubMedArticleParser())
    req = PmidIngestionRequest(pmids=("1001", "1002"), save_raw=True, stop_on_error=False)
    result = p.ingest_by_pmids(req)

    assert len(result.failed_batches) == 1
    assert result.failed_batches[0].error_type == "raw_store_error"
    assert "Disk full" in result.failed_batches[0].reason
    assert len(result.documents) == 0


def test_ingest_raw_store_failure_stop_on_error_raises(
    mock_client: MagicMock,
) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )
    mock_store = MagicMock(spec=RawPubMedStore)
    mock_store.compute_hash.return_value = "fakehash123"
    mock_store.save.side_effect = OSError("Permission denied")

    p = PubMedIngestionPipeline(client=mock_client, store=mock_store, parser=PubMedArticleParser())
    req = PmidIngestionRequest(pmids=("1001", "1002"), save_raw=True, stop_on_error=True)
    with pytest.raises(PubMedPipelineError, match="storage failure"):
        p.ingest_by_pmids(req)


# -----------------------------------------------------------------------------
# Missing Requested PMIDs & Fault Tolerance
# -----------------------------------------------------------------------------


def test_ingest_missing_pmids_recorded_as_failures(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    # Requested 1001, 1002, 1003, but XML contains only 1001 and 1002
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002", "1003"),
    )

    req = PmidIngestionRequest(pmids=("1001", "1002", "1003"))
    result = pipeline.ingest_by_pmids(req)

    assert result.is_complete_success is False
    assert result.is_partial_success is True
    assert len(result.documents) == 2
    assert len(result.failed_records) == 1
    missing_failure = result.failed_records[0]
    assert missing_failure.pmid == "1003"
    assert "not present in EFetch response" in missing_failure.reason


def test_ingest_record_parse_failure_quarantined_as_failed_record(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    # XML contains 2001 (valid) and 2002 (missing title)
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_WITH_FAILURE,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_WITH_FAILURE),
        requested_pmids=("2001", "2002"),
    )

    req = PmidIngestionRequest(pmids=("2001", "2002"))
    result = pipeline.ingest_by_pmids(req)

    assert result.is_complete_success is False
    assert result.is_partial_success is True
    assert len(result.documents) == 1
    assert result.documents[0].identifiers.pmid == "2001"
    assert len(result.failed_records) == 1
    assert result.failed_records[0].pmid == "2002"
    assert "Record lacks required title" in result.failed_records[0].reason


def test_ingest_duplicate_pmids_in_efetch_first_wins(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    # XML contains PMID 3001 twice
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_DUPLICATES,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_DUPLICATES),
        requested_pmids=("3001",),
    )

    req = PmidIngestionRequest(pmids=("3001",))
    result = pipeline.ingest_by_pmids(req)

    assert len(result.documents) == 1
    assert result.documents[0].title == "First Instance Title"


def test_ingest_batch_network_failure_continue(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    # Batch 0 succeeds, Batch 1 network fails, Batch 2 succeeds
    resp_1 = RawPubMedResponse(
        raw_content=b"""<PubmedArticleSet>
            <PubmedArticle>
                <MedlineCitation>
                    <PMID>1</PMID>
                    <Article>
                        <ArticleTitle>Doc 1</ArticleTitle>
                        <Journal><Title>J</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
                    </Article>
                </MedlineCitation>
            </PubmedArticle>
        </PubmedArticleSet>""",
        content_type="text/xml",
        response_size_bytes=100,
        requested_pmids=("1",),
    )
    resp_3 = RawPubMedResponse(
        raw_content=b"""<PubmedArticleSet>
            <PubmedArticle>
                <MedlineCitation>
                    <PMID>3</PMID>
                    <Article>
                        <ArticleTitle>Doc 3</ArticleTitle>
                        <Journal><Title>J</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
                    </Article>
                </MedlineCitation>
            </PubmedArticle>
        </PubmedArticleSet>""",
        content_type="text/xml",
        response_size_bytes=100,
        requested_pmids=("3",),
    )

    mock_client.fetch_batch.side_effect = [
        resp_1,
        PubMedHTTPError(message="HTTP 500 server error", status_code=500),
        resp_3,
    ]

    req = PmidIngestionRequest(pmids=("1", "2", "3"), batch_size=1, stop_on_error=False)
    result = pipeline.ingest_by_pmids(req)

    assert result.is_partial_success is True
    assert len(result.documents) == 2
    assert result.documents[0].identifiers.pmid == "1"
    assert result.documents[1].identifiers.pmid == "3"
    assert len(result.failed_batches) == 1
    assert result.failed_batches[0].batch_index == 1
    assert result.failed_batches[0].error_type == "network_error"
    assert "HTTP 500" in result.failed_batches[0].reason


def test_ingest_batch_network_failure_stop_on_error(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.fetch_batch.side_effect = PubMedHTTPError(
        message="HTTP 500 server error", status_code=500
    )

    req = PmidIngestionRequest(pmids=("1",), stop_on_error=True)
    with pytest.raises(PubMedPipelineError, match="fetch failure"):
        pipeline.ingest_by_pmids(req)


def test_ingest_malformed_xml_records_batch_failure(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=b"<broken-xml",
        content_type="text/xml",
        response_size_bytes=11,
        requested_pmids=("1",),
    )

    req = PmidIngestionRequest(pmids=("1",), stop_on_error=False)
    result = pipeline.ingest_by_pmids(req)

    assert len(result.failed_batches) == 1
    assert result.failed_batches[0].error_type == "malformed_xml"
    assert "Malformed XML payload" in result.failed_batches[0].reason


# -----------------------------------------------------------------------------
# Manifest & Deterministic Output Tests
# -----------------------------------------------------------------------------


def test_ingest_manifest_dict_is_metadata_only(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )

    req = PmidIngestionRequest(pmids=("1001", "1002"))
    result = pipeline.ingest_by_pmids(req)

    manifest = result.to_manifest_dict()
    assert "run_id" in manifest
    assert "started_at" in manifest
    assert "parameters" in manifest
    assert manifest["counts"]["ingested_documents"] == 2
    assert manifest["counts"]["failed_records"] == 0
    assert manifest["ingested_document_ids"] == [
        "clinsearch:pmid:1001",
        "clinsearch:pmid:1002",
    ]
    # Verify full document bodies are NOT dumped into manifest
    assert "documents" not in manifest
    assert "Article One Title" not in str(manifest)


def test_ingest_deterministic_document_output_across_runs(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=SAMPLE_XML_1,
        content_type="text/xml",
        response_size_bytes=len(SAMPLE_XML_1),
        requested_pmids=("1001", "1002"),
    )

    req = PmidIngestionRequest(pmids=("1001", "1002"))
    result_1 = pipeline.ingest_by_pmids(req)
    result_2 = pipeline.ingest_by_pmids(req)

    # Wall-clock run_id differs
    assert result_1.run_id != result_2.run_id

    # Document contents and IDs are strictly identical
    assert len(result_1.documents) == len(result_2.documents)
    for d1, d2 in zip(result_1.documents, result_2.documents, strict=True):
        assert d1.document_id == d2.document_id
        assert d1.title == d2.title
        assert d1.identifiers == d2.identifiers

    # Raw file hashes are identical
    assert (
        result_1.batch_summaries[0].raw_payload_hash == result_2.batch_summaries[0].raw_payload_hash
    )


# -----------------------------------------------------------------------------
# Real M1.3 Fixture Regression
# -----------------------------------------------------------------------------


def test_ingest_real_m1_3_fixture_end_to_end(
    pipeline: PubMedIngestionPipeline, mock_client: MagicMock
) -> None:
    assert FIXTURE_PATH.exists()
    raw_bytes = FIXTURE_PATH.read_bytes()
    expected_pmids = ("42796321", "42796287", "42794995", "42794984", "42794930")

    mock_client.search.return_value = PubMedSearchResult(
        count=5,
        retmax=5,
        retstart=0,
        id_list=expected_pmids,
    )
    mock_client.fetch_batch.return_value = RawPubMedResponse(
        raw_content=raw_bytes,
        content_type="text/xml",
        response_size_bytes=len(raw_bytes),
        requested_pmids=expected_pmids,
    )

    req = QueryIngestionRequest(query="machine learning radiology", max_results=5)
    result = pipeline.ingest_by_query(req)

    assert result.is_complete_success is True
    assert len(result.documents) == 5
    for doc in result.documents:
        assert isinstance(doc, BiomedicalDocument)
        assert doc.identifiers.pmid in expected_pmids
        assert doc.journal is not None
        assert doc.journal.pages is None  # strict pagination isolation
    assert len(result.failed_records) == 0
    assert len(result.failed_batches) == 0


@pytest.mark.usefixtures("pubmed_test_env")
def test_pipeline_default_collaborators() -> None:
    pipe = PubMedIngestionPipeline()
    assert pipe.client is not None
    assert pipe.store is not None
    assert pipe.parser is not None
