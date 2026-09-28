"""Unit tests for the CLI ingest subcommand."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from clinsearch.cli import main
from clinsearch.data.models import (
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)
from clinsearch.data.pubmed.exceptions import PubMedPipelineError
from clinsearch.data.pubmed.pipeline_models import (
    IngestionParameters,
    IngestionResult,
)


@pytest.fixture(autouse=True)
def _mock_pubmed_env(pubmed_test_env: None) -> None:
    """Ensure deterministic offline PubMed environment for CLI ingest commands."""


def _make_dummy_result(
    *,
    success: bool = True,
    doc_count: int = 1,
) -> IngestionResult:
    docs = (
        tuple(
            BiomedicalDocument(
                document_id=f"clinsearch:pmid:{i}",
                identifiers=DocumentIdentifiers(pmid=str(i)),
                title=f"Sample Title {i}",
                publication_date=PublicationDate(year=2024),
                provenance=Provenance(source="pubmed"),
            )
            for i in range(1, doc_count + 1)
        )
        if success
        else ()
    )

    return IngestionResult(
        run_id="test-run-id-123",
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        duration_seconds=1.23,
        parameters=IngestionParameters(
            mode="query",
            query="test",
            batch_size=200,
            save_raw=True,
            stop_on_error=False,
        ),
        requested_pmids=(tuple(str(i) for i in range(1, doc_count + 1)) if success else ()),
        documents=docs,
        total_requested_count=doc_count if success else 0,
        unique_requested_count=doc_count if success else 0,
    )


def test_cli_ingest_query_success(capsys: pytest.CaptureFixture[str]) -> None:
    dummy_result = _make_dummy_result(success=True, doc_count=2)
    with patch(
        "clinsearch.data.pubmed.PubMedIngestionPipeline.ingest_by_query",
        return_value=dummy_result,
    ):
        exit_code = main(["ingest", "--query", "radiology ai", "--max-results", "10"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "PubMed Ingestion Summary" in captured.out
    assert "Run ID:            test-run-id-123" in captured.out
    assert "Ingested Docs:     2" in captured.out


def test_cli_ingest_pmids_success(capsys: pytest.CaptureFixture[str]) -> None:
    dummy_result = _make_dummy_result(success=True, doc_count=1)
    with patch(
        "clinsearch.data.pubmed.PubMedIngestionPipeline.ingest_by_pmids",
        return_value=dummy_result,
    ):
        exit_code = main(["ingest", "--pmids", "42796321,42796287"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "PubMed Ingestion Summary" in captured.out


def test_cli_ingest_with_manifest_output(tmp_path: Path) -> None:
    dummy_result = _make_dummy_result(success=True, doc_count=1)
    manifest_file = tmp_path / "out" / "audit_manifest.json"

    with patch(
        "clinsearch.data.pubmed.PubMedIngestionPipeline.ingest_by_query",
        return_value=dummy_result,
    ):
        exit_code = main(
            [
                "ingest",
                "--query",
                "radiology",
                "--manifest-out",
                str(manifest_file),
            ]
        )

    assert exit_code == 0
    assert manifest_file.exists()
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert data["run_id"] == "test-run-id-123"
    assert data["counts"]["ingested_documents"] == 1


def test_cli_ingest_failure_returns_exit_code_1(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch(
        "clinsearch.data.pubmed.PubMedIngestionPipeline.ingest_by_query",
        side_effect=PubMedPipelineError("Fatal connection error"),
    ):
        exit_code = main(["ingest", "--query", "failing query"])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "Ingestion failed: Fatal connection error" in captured.err


def test_cli_ingest_mutually_exclusive_args() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["ingest", "--query", "q", "--pmids", "123"])
    assert exc_info.value.code != 0
