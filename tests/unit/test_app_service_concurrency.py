"""Unit tests for thread-safe lazy model initialization in ClinSearchAppService."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from clinsearch.core.config import Settings
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.models import EmbeddingConfig
from clinsearch.data.indexing.builder import build_persistent_index
from clinsearch.service.app_service import ClinSearchAppService, resolve_runtime_device
from tests.conftest import MockOfflineEmbedder, _create_test_document


@pytest.fixture
def concurrency_index_env(tmp_path: Path) -> dict[str, Any]:
    """Fixture creating a verified persistent index for concurrency tests."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"
    corpus = DocumentCorpus(corpus_dir=corpus_dir)

    doc = _create_test_document(
        "doc_conc_01",
        "123456",
        "Concurrent Access Title",
        "Clinical study of concurrent query evaluation and reranking.",
    )
    corpus.add(doc)
    corpus.create_snapshot("snap_conc")

    embed_config = EmbeddingConfig(device="cpu")
    embedder = MockOfflineEmbedder(config_fingerprint=embed_config.fingerprint)

    build_persistent_index(
        corpus=corpus,
        snapshot_id="snap_conc",
        output_dir=index_dir,
        index_id="idx_conc",
        embedder=embedder,
    )

    settings = Settings(
        index_dir=index_dir,
        corpus_dir=corpus_dir,
        default_index_id="idx_conc",
        generation_mode="mock",
        device="cpu",
    )

    return {
        "index_dir": index_dir,
        "corpus_dir": corpus_dir,
        "index_id": "idx_conc",
        "settings": settings,
        "embedder": embedder,
    }


def test_resolve_runtime_device() -> None:
    """Verify resolve_runtime_device maps auto/cpu/cuda correctly."""
    assert resolve_runtime_device("cpu") == "cpu"
    assert resolve_runtime_device("cuda") == "cuda"
    resolved_auto = resolve_runtime_device("auto")
    assert resolved_auto in ("cpu", "cuda")


def test_concurrent_lazy_initialization_once(concurrency_index_env: dict[str, Any]) -> None:
    """Verify that multiple concurrent threads trigger lazy model initialization exactly once."""
    env = concurrency_index_env
    service = ClinSearchAppService(
        index_id=env["index_id"],
        index_dir=env["index_dir"],
        settings=env["settings"],
    )

    # Attach mock tracker on embedder
    init_counter = {"query_encoder": 0, "cross_encoder": 0, "generator": 0}

    def mock_load_query_encoder(_cfg: Any) -> None:
        init_counter["query_encoder"] += 1
        service._embedder._query_model = object()

    def mock_load_cross_encoder() -> None:
        init_counter["cross_encoder"] += 1
        service._reranker._initialized = True

    def mock_load_generator() -> None:
        init_counter["generator"] += 1
        service._generator._initialized = True

    service._embedder._load_query_encoder = MagicMock(  # type: ignore[method-assign]
        side_effect=mock_load_query_encoder
    )
    service._reranker._ensure_initialized = MagicMock(  # type: ignore[method-assign]
        side_effect=mock_load_cross_encoder
    )
    service._generator._ensure_initialized = MagicMock(  # type: ignore[method-assign]
        side_effect=mock_load_generator
    )

    def worker_ensure() -> None:
        service._ensure_query_encoder()
        service._ensure_cross_encoder()
        service._ensure_generator(service._generator)

    num_threads = 12
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker_ensure) for _ in range(num_threads)]
        for f in concurrent.futures.as_completed(futures):
            f.result()

    # Initialization must have been invoked exactly ONCE per model
    assert init_counter["query_encoder"] == 1
    assert init_counter["cross_encoder"] == 1
    assert init_counter["generator"] == 1
