"""Unit tests for ClinSearch unified CLI commands."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clinsearch.cli import main
from clinsearch.data.corpus.ingest import CorpusIngestionResult
from clinsearch.data.indexing.exceptions import IndexNotFoundError
from clinsearch.generation.models import (
    GenerationProvenance,
    RagResponse,
    RetrievalProvenance,
    StageLatencies,
    ValidationProvenance,
)
from clinsearch.retrieval.models import RetrievalResult


class TestCliCorpusIngest:
    """Tests for 'clinsearch corpus ingest'."""

    @pytest.fixture(autouse=True)
    def _mock_pubmed_env(self, pubmed_test_env: None) -> None:
        """Ensure deterministic offline PubMed environment for corpus ingest commands."""

    @patch("clinsearch.data.corpus.ingest.ingest_to_corpus")
    def test_corpus_ingest_query(
        self, mock_ingest, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ):
        mock_ingest.return_value = CorpusIngestionResult(
            run_id="run_01",
            ingested_count=5,
            added_count=4,
            duplicate_count=0,
            conflict_count=0,
            failed_record_count=0,
            failed_batch_count=0,
            duration_seconds=1.5,
            snapshot_id="snap_123",
        )

        exit_code = main(
            [
                "corpus",
                "ingest",
                "--query",
                "paxlovid",
                "--corpus-dir",
                str(tmp_path / "corpus"),
                "--snapshot-id",
                "snap_123",
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Corpus Ingestion Summary" in captured.out
        assert "Ingested Documents: 5" in captured.out
        assert "Snapshot ID:        snap_123" in captured.out

    @patch("clinsearch.data.corpus.ingest.ingest_to_corpus")
    def test_corpus_ingest_pmids(
        self, mock_ingest, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ):
        mock_ingest.return_value = CorpusIngestionResult(
            run_id="run_02",
            ingested_count=2,
            added_count=2,
            duplicate_count=0,
            conflict_count=0,
            failed_record_count=0,
            failed_batch_count=0,
            duration_seconds=0.8,
        )

        exit_code = main(
            [
                "corpus",
                "ingest",
                "--pmids",
                "12345,67890",
                "--corpus-dir",
                str(tmp_path / "corpus"),
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Ingested Documents: 2" in captured.out


class TestCliIndexBuild:
    """Tests for 'clinsearch index build'."""

    @patch("clinsearch.data.indexing.builder.build_persistent_index")
    def test_index_build_success(
        self, mock_build, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ):
        mock_build.return_value = tmp_path / "indexes" / "idx_01"

        exit_code = main(
            [
                "index",
                "build",
                "--snapshot-id",
                "snap_01",
                "--corpus-dir",
                str(tmp_path / "corpus"),
                "--index-dir",
                str(tmp_path / "indexes"),
                "--index-id",
                "idx_01",
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Persistent Index Build Summary" in captured.out
        assert "Bound Snapshot ID:  snap_01" in captured.out

    def test_index_build_missing_snapshot_id_exits_2(self):
        """Verify omitting --snapshot-id results in argparse syntax failure (exit code 2)."""
        with pytest.raises(SystemExit) as exc_info:
            main(["index", "build"])
        assert exc_info.value.code == 2


def _make_dummy_rag_response(qid: str = "q_ask") -> RagResponse:
    return RagResponse(
        query_id=qid,
        question="What is Paxlovid?",
        answer="Paxlovid is an antiviral medication.",
        claims=(),
        citations=(),
        evidence=(),
        insufficient_evidence=False,
        retrieval_provenance=RetrievalProvenance(
            index_id="demo_v1",
            query_fingerprint="aaaaaaaaaaaaaaaa",
            candidates_retrieved=0,
        ),
        generation_provenance=GenerationProvenance(
            provider="mock",
            model_id="test",
            model_revision="1",
            template_version="v1.0.0",
            generation_config_fingerprint="bbbbbbbbbbbbbbbb",
            prompt_tokens=50,
            completion_tokens=20,
        ),
        validation_provenance=ValidationProvenance(is_valid=True),
        stage_latencies_ms=StageLatencies(total_latency_ms=45.0),
        created_at=datetime.now(UTC),
    )


class TestCliSearchAndAsk:
    """Tests for 'clinsearch search' and 'clinsearch ask'."""

    @patch("clinsearch.service.app_service.ClinSearchAppService")
    def test_search_text_and_json(self, mock_service_cls, capsys: pytest.CaptureFixture[str]):
        dummy_result = RetrievalResult(
            query_id="q_test",
            query_text="paxlovid",
            query_config_fingerprint="aaaaaaaaaaaaaaaa",
            index_id="demo_v1",
            fusion_strategy="rrf",
            candidates=(),
            stage_latencies_ms={"dense": 5.0, "lexical": 5.0},
            created_at=datetime.now(UTC),
        )
        mock_app = MagicMock()
        mock_app.index_id = "demo_v1"
        mock_app.search.return_value = dummy_result
        mock_service_cls.return_value = mock_app

        # Text mode
        exit_code = main(["search", "paxlovid"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Retrieval Results (Query: 'paxlovid')" in captured.out

        # JSON mode
        exit_code = main(["search", "paxlovid", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["query_id"] == "q_test"

    @patch("clinsearch.service.app_service.ClinSearchAppService")
    def test_ask_text_and_json(self, mock_service_cls, capsys: pytest.CaptureFixture[str]):
        dummy_response = _make_dummy_rag_response("q_ask")
        mock_app = MagicMock()
        mock_app.ask.return_value = dummy_response
        mock_service_cls.return_value = mock_app

        # Call with explicit mock mode
        exit_code = main(["ask", "What is Paxlovid?", "--mode", "mock"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Evidence-Grounded Biomedical Answer" in captured.out
        assert "Paxlovid is an antiviral medication." in captured.out

        # Call with --json
        exit_code = main(["ask", "What is Paxlovid?", "--mode", "mock", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["answer"] == "Paxlovid is an antiviral medication."


class TestCliEval:
    """Tests for 'clinsearch eval'."""

    def test_eval_missing_benchmark_exits_1(self, capsys: pytest.CaptureFixture[str]):
        exit_code = main(
            [
                "eval",
                "--mode",
                "rag",
                "--benchmark",
                "non_existent_file.json",
            ]
        )
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "Error [Benchmark Not Found]" in captured.err

    @patch("clinsearch.service.app_service.ClinSearchAppService")
    def test_eval_default_is_rag(self, mock_service_cls, capsys: pytest.CaptureFixture[str]):
        mock_app = MagicMock()

        def fake_ask(question, top_k, query_id):
            _ = (question, top_k)
            return _make_dummy_rag_response(query_id)

        mock_app.ask.side_effect = fake_ask
        mock_service_cls.return_value = mock_app

        exit_code = main(["eval", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "metrics" in data
        assert data["dataset_id"] == "biomedical_rag_eval_v1"

    @patch("clinsearch.service.app_service.ClinSearchAppService")
    def test_eval_retrieval_mode(self, mock_service_cls, capsys: pytest.CaptureFixture[str]):
        mock_app = MagicMock()

        def fake_search(query_text, top_k, query_id):
            _ = top_k
            return RetrievalResult(
                query_id=query_id,
                query_text=query_text,
                query_config_fingerprint="aaaaaaaaaaaaaaaa",
                index_id="demo_v1",
                fusion_strategy="rrf",
                candidates=(),
                stage_latencies_ms={"dense": 5.0, "lexical": 5.0},
                created_at=datetime.now(UTC),
            )

        mock_app.search.side_effect = fake_search
        mock_service_cls.return_value = mock_app

        exit_code = main(["eval", "--mode", "retrieval", "--json"])
        assert exit_code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "metrics" in data
        assert data["dataset_id"] == "clinsearch_eval_v1"


class TestCliErrorHandling:
    """Tests for CLI exception handling and exit codes."""

    @patch("clinsearch.service.app_service.ClinSearchAppService")
    def test_domain_error_returns_exit_code_1(
        self, mock_service_cls, capsys: pytest.CaptureFixture[str]
    ):
        mock_service_cls.side_effect = IndexNotFoundError("Index 'missing' not found.")

        exit_code = main(["search", "test"])
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "Error: Index 'missing' not found." in captured.err
