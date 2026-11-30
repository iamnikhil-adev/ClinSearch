"""Unit tests for FastAPI application factory, lifecycle, health, stats, and docs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clinsearch import __version__
from clinsearch.api.app import create_app
from clinsearch.core.config import Settings
from clinsearch.data.indexing.exceptions import IndexIntegrityError, IndexNotFoundError
from clinsearch.service.app_service import ClinSearchAppService


def test_create_app_with_explicit_service(test_index_environment):
    """Verify create_app succeeds and binds provided AppService."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    app = create_app(service=service)
    assert app.state.service is service

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == __version__
    assert data["index_id"] == env["index_id"]
    assert data["device"] in ("cpu", "cuda")


def test_create_app_startup_failure_missing_index(tmp_path: Path):
    """Verify application creation fails fast when configured index does not exist."""
    settings = Settings(
        index_dir=tmp_path / "empty_indexes",
        default_index_id="nonexistent_index",
    )
    with pytest.raises(IndexNotFoundError):
        create_app(index_id="nonexistent_index", settings=settings)


def test_create_app_startup_failure_corrupt_manifest(test_index_environment):
    """Verify application creation fails fast when index manifest is corrupted."""
    env = test_index_environment
    idx_dir = env["index_dir"] / env["index_id"]
    manifest_file = idx_dir / "manifest.json"
    manifest_file.write_text("invalid json content!", encoding="utf-8")

    with pytest.raises(IndexIntegrityError):
        create_app(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
        )


def test_health_does_not_load_neural_models(test_index_environment):
    """Verify GET /health checks operational readiness without loading neural models."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    app = create_app(service=service)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == __version__
    assert data["index_id"] == env["index_id"]
    assert data["device"] == "cpu"

    # Neural weights must remain unloaded
    loaded = service.get_stats().models_loaded
    assert loaded == {"query_encoder": False, "cross_encoder": False, "generator": False}


def test_stats_does_not_load_neural_models(test_index_environment):
    """Verify GET /api/v1/stats returns authoritative stats without loading weights."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    app = create_app(service=service)
    client = TestClient(app)

    response = client.get("/api/v1/stats")
    assert response.status_code == 200
    data = response.json()

    assert data["version"] == __version__
    assert data["index_id"] == env["index_id"]
    assert data["total_chunks"] >= 2
    assert data["models_loaded"] == {
        "query_encoder": False,
        "cross_encoder": False,
        "generator": False,
    }
    assert data["device"] == "cpu"
    assert data["generation_mode"] == "real"

    # Verify again that models were not loaded
    assert service.get_stats().models_loaded == {
        "query_encoder": False,
        "cross_encoder": False,
        "generator": False,
    }


def test_openapi_docs_endpoint(test_index_environment):
    """Verify Swagger UI /docs is accessible."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    app = create_app(service=service)
    client = TestClient(app)

    response = client.get("/docs")
    assert response.status_code == 200
    assert "Swagger UI" in response.text


@pytest.mark.parametrize("level", ["retrieval", "all"])
def test_startup_warmup_runs_in_background(level: str) -> None:
    """With warmup enabled, startup triggers a background warm-up at that level."""
    import threading
    from unittest.mock import MagicMock

    done = threading.Event()
    service = MagicMock(spec=ClinSearchAppService)
    service.warm_up.side_effect = lambda _level: done.set()

    app = create_app(service=service, settings=Settings(warmup=level))  # type: ignore[arg-type]
    with TestClient(app):
        assert done.wait(timeout=5)
    service.warm_up.assert_called_once_with(level)


def test_startup_warmup_failure_does_not_break_startup() -> None:
    """A failing warm-up is logged and the app keeps serving."""
    import threading
    from unittest.mock import MagicMock

    attempted = threading.Event()

    def boom(_level: str) -> None:
        attempted.set()
        raise RuntimeError("download failed")

    service = MagicMock(spec=ClinSearchAppService)
    service.warm_up.side_effect = boom
    app = create_app(service=service, settings=Settings(warmup="retrieval"))
    with TestClient(app):
        assert attempted.wait(timeout=5)


def test_no_warmup_by_default(test_index_environment):
    """Default settings keep model loading fully lazy."""
    env = test_index_environment
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )
    with TestClient(create_app(service=service, settings=env["settings"])):
        pass
    loaded = service.get_stats().models_loaded
    assert loaded == {"query_encoder": False, "cross_encoder": False, "generator": False}
