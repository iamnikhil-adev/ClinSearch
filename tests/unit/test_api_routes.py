"""Unit tests for REST API endpoints and error status mappings."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from clinsearch.api.app import create_app
from clinsearch.data.embeddings.exceptions import ModelLoadError as EmbeddingModelLoadError
from clinsearch.data.indexing.exceptions import IndexIntegrityError, IndexNotFoundError
from clinsearch.generation.exceptions import (
    ContextOverflowError,
    GenerationError,
    MalformedOutputError,
)
from clinsearch.retrieval.exceptions import IncompatibleQueryError
from clinsearch.service.app_service import ClinSearchAppService
from tests.conftest import MockOfflineEmbedder, _make_mock_reranker


@pytest.fixture
def api_client(test_index_environment: dict[str, Any]) -> tuple[TestClient, ClinSearchAppService]:
    """Fixture providing a TestClient with verified test index and offline mocks."""
    env = test_index_environment
    mock_embedder = MockOfflineEmbedder(config_fingerprint=env["embed_config"].fingerprint)
    mock_reranker = _make_mock_reranker()
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
        embedder=mock_embedder,  # type: ignore[arg-type]
        embedding_config=env["embed_config"],
        reranker=mock_reranker,
    )
    app = create_app(service=service)
    return TestClient(app), service


def test_search_endpoint_success(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify POST /api/v1/search returns valid RetrievalResult."""
    client, _ = api_client
    payload = {"query": "Paxlovid efficacy in covid", "top_k": 5}
    response = client.post("/api/v1/search", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["query_id"].startswith("q_")
    assert data["query_text"] == "Paxlovid efficacy in covid"
    assert "candidates" in data
    assert len(data["candidates"]) > 0
    candidate = data["candidates"][0]
    assert "chunk_id" in candidate
    assert "rerank_score" in candidate
    # Every candidate's passage text is returned so clients can display results
    assert set(data["passages"]) == {c["chunk_id"] for c in data["candidates"]}
    assert all(text.strip() for text in data["passages"].values())


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {"query": "", "top_k": 5},  # empty query min_length=1
        {"query": "valid query", "top_k": 0},  # top_k ge=1
        {"query": "valid query", "top_k": 101},  # top_k le=100
        {"top_k": 5},  # missing query
    ],
)
def test_search_endpoint_validation_errors(
    api_client: tuple[TestClient, ClinSearchAppService],
    invalid_payload: dict[str, Any],
) -> None:
    """Verify POST /api/v1/search returns 422 for invalid payloads."""
    client, _ = api_client
    response = client.post("/api/v1/search", json=invalid_payload)
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    assert data.get("error_type") == "RequestValidationError"


def test_ask_endpoint_mock_mode(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify POST /api/v1/ask executes cleanly in mock mode."""
    client, _ = api_client
    payload = {
        "question": "Does Paxlovid reduce hospitalization in high-risk patients?",
        "top_k": 3,
        "mode": "mock",
    }
    response = client.post("/api/v1/ask", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["question"] == payload["question"]
    assert "insufficient_evidence" in data
    assert "evidence" in data
    assert len(data["evidence"]) > 0
    # Offline mode answers from the retrieved evidence rather than a canned response
    assert data["generation_provenance"]["provider"] == "mock-extractive"
    assert data["insufficient_evidence"] is False
    assert "Paxlovid" in data["answer"]
    assert data["validation_provenance"]["is_valid"] is True


def test_ask_endpoint_mock_mode_abstains_on_unrelated_question(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Offline mode abstains when no evidence sentence relates to the question."""
    client, _ = api_client
    payload = {"question": "What is the boiling point of mercury?", "top_k": 3, "mode": "mock"}
    response = client.post("/api/v1/ask", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["insufficient_evidence"] is True
    assert data["claims"] == []


def test_ask_endpoint_real_mode_with_mocked_generator(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify POST /api/v1/ask works in real mode with generator boundary mocked offline."""
    from clinsearch.generation.protocols import GenerationOutput

    client, service = api_client

    def fake_generate(_prompt: Any, _config: Any) -> GenerationOutput:
        service._generator._initialized = True
        return GenerationOutput(
            raw_text=(
                '{"answer_text": "Paxlovid reduces hospitalization.", "claims": '
                '[{"claim_id": "C1", "text": "Paxlovid reduces hospitalization.", '
                '"citations": ["E1"]}], "citations_used": ["E1"], '
                '"insufficient_evidence": false}'
            ),
            prompt_tokens=50,
            completion_tokens=20,
            latency_ms=15.0,
        )

    service._generator._context_limit = 32768

    with (
        patch.object(service._generator, "generate", side_effect=fake_generate),
        patch.object(service._generator, "_ensure_initialized", return_value=None),
    ):
        payload = {
            "question": "What is the efficacy of Paxlovid?",
            "top_k": 2,
            "mode": "real",
        }
        response = client.post("/api/v1/ask", json=payload)

        assert response.status_code == 200
        data = response.json()
        assert data["question"] == payload["question"]
        assert "Paxlovid reduces hospitalization" in data["answer"]
        assert len(data["claims"]) == 1
        assert data["claims"][0]["citations"] == ["E1"]


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {"question": "", "top_k": 5, "mode": "real"},  # empty question
        {"question": "Valid question?", "top_k": 0, "mode": "real"},  # top_k < 1
        {"question": "Valid question?", "top_k": 25, "mode": "real"},  # top_k > 20
        {"question": "Valid question?", "top_k": 5, "mode": "unsupported"},  # invalid mode
    ],
)
def test_ask_endpoint_validation_errors(
    api_client: tuple[TestClient, ClinSearchAppService],
    invalid_payload: dict[str, Any],
) -> None:
    """Verify POST /api/v1/ask returns 422 for invalid payloads."""
    client, _ = api_client
    response = client.post("/api/v1/ask", json=invalid_payload)
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
    assert data.get("error_type") == "RequestValidationError"


def test_error_mapping_index_not_found(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 404 response on IndexNotFoundError."""
    client, service = api_client
    with patch.object(
        service, "search", side_effect=IndexNotFoundError("Index not found: demo_idx")
    ):
        response = client.post("/api/v1/search", json={"query": "test query", "top_k": 5})
        assert response.status_code == 404
        data = response.json()
        assert data["error_type"] == "IndexNotFoundError"
        assert "demo_idx" in data["detail"]


def test_error_mapping_incompatible_query(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 400 response on IncompatibleQueryError."""
    client, service = api_client
    with patch.object(service, "search", side_effect=IncompatibleQueryError("Dimension mismatch")):
        response = client.post("/api/v1/search", json={"query": "test query", "top_k": 5})
        assert response.status_code == 400
        data = response.json()
        assert data["error_type"] == "IncompatibleQueryError"


def test_error_mapping_context_overflow(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 400 response on ContextOverflowError."""
    client, service = api_client
    with patch.object(service, "ask", side_effect=ContextOverflowError("Context exceeded 4096")):
        response = client.post("/api/v1/ask", json={"question": "overflow query?", "top_k": 5})
        assert response.status_code == 400
        data = response.json()
        assert data["error_type"] == "ContextOverflowError"


def test_error_mapping_malformed_output(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 502 response on MalformedOutputError."""
    client, service = api_client
    with patch.object(
        service, "ask", side_effect=MalformedOutputError("JSON schema parse failure")
    ):
        response = client.post("/api/v1/ask", json={"question": "malformed query?", "top_k": 5})
        assert response.status_code == 502
        data = response.json()
        assert data["error_type"] == "MalformedOutputError"


def test_error_mapping_generation_error(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 502 response on GenerationError."""
    client, service = api_client
    with patch.object(service, "ask", side_effect=GenerationError("Inference failed")):
        response = client.post("/api/v1/ask", json={"question": "gen fail query?", "top_k": 5})
        assert response.status_code == 502
        data = response.json()
        assert data["error_type"] == "GenerationError"


def test_error_mapping_model_load_error(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 503 response on ModelLoadError."""
    client, service = api_client
    with patch.object(service, "search", side_effect=EmbeddingModelLoadError("Weights missing")):
        response = client.post("/api/v1/search", json={"query": "test query", "top_k": 5})
        assert response.status_code == 503
        data = response.json()
        assert data["error_type"] == "ModelLoadError"


def test_error_mapping_index_integrity_error(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 500 response on IndexIntegrityError."""
    client, service = api_client
    with patch.object(
        service,
        "search",
        side_effect=IndexIntegrityError("Corrupt index: C:/secret/path"),
    ):
        response = client.post("/api/v1/search", json={"query": "test query", "top_k": 5})
        assert response.status_code == 500
        data = response.json()
        assert data["error_type"] == "IndexIntegrityError"
        # Verify raw filesystem path is sanitized and not exposed
        assert "secret" not in data["detail"]
        assert "C:/" not in data["detail"]


def test_error_mapping_unhandled_exception(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Verify 500 response on unhandled server error."""
    _, service = api_client
    app = create_app(service=service)
    client = TestClient(app, raise_server_exceptions=False)
    with patch.object(service, "search", side_effect=RuntimeError("Unexpected memory error")):
        response = client.post("/api/v1/search", json={"query": "test query", "top_k": 5})
        assert response.status_code == 500
        data = response.json()
        assert data["error_type"] == "InternalServerError"
        assert "Unexpected memory error" not in data["detail"]  # sanitized


def test_search_reports_original_query_after_brand_expansion(
    api_client: tuple[TestClient, ClinSearchAppService],
) -> None:
    """Brand-name expansion is internal; the API echoes the query as typed."""
    client, _ = api_client
    response = client.post("/api/v1/search", json={"query": "Paxlovid outcomes", "top_k": 2})
    assert response.status_code == 200
    assert response.json()["query_text"] == "Paxlovid outcomes"
