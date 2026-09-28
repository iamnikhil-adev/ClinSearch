"""Pytest configuration and shared fixtures for ClinSearch test suites."""

from __future__ import annotations

import os
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

import clinsearch.retrieval  # noqa: F401
from clinsearch.core.config import Settings, get_settings
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig, QueryEmbedding
from clinsearch.data.indexing.builder import build_persistent_index
from clinsearch.data.models import (
    AbstractSection,
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)
from clinsearch.reranking.medcpt_reranker import MedCPTReranker


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Generator[None, Any]:
    """Isolate tests from ambient CLINSEARCH_ environment variables."""
    # Remove any existing CLINSEARCH_ environment variables
    for key in list(os.environ.keys()):
        if key.startswith("CLINSEARCH_"):
            monkeypatch.delenv(key, raising=False)

    # Clear cached settings before and after test
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def pubmed_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide deterministic offline email configuration for PubMed clients."""
    monkeypatch.setenv("CLINSEARCH_PUBMED_EMAIL", "test-offline@example.org")


@pytest.fixture
def sample_settings() -> Settings:
    """Provide a default Settings instance for tests."""
    return Settings()


def _create_test_document(doc_id: str, pmid: str, title: str, text: str) -> BiomedicalDocument:
    return BiomedicalDocument(
        document_id=doc_id,
        identifiers=DocumentIdentifiers(pmid=pmid),
        title=title,
        abstract=(
            AbstractSection(
                text=text,
                label="RESULTS",
            ),
        ),
        publication_date=PublicationDate(year=2024),
        provenance=Provenance(
            source="pubmed",
            schema_version="1.0.0",
            ingested_at=datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC),
        ),
    )


class MockOfflineEmbedder:
    """Mock embedder providing deterministic vectors offline."""

    def __init__(self, config_fingerprint: str | None = None) -> None:
        self._doc_model: object | None = None
        self._query_model: object | None = None
        self._config_fingerprint = config_fingerprint

    def embed_chunks(self, chunks: Any, config: EmbeddingConfig) -> EmbeddingBatch:
        self._doc_model = object()  # simulate model load
        chunk_ids = tuple(c.chunk_id for c in chunks)
        count = len(chunk_ids)
        vectors = np.ones((count, 768), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norm_vectors = vectors / norms
        return EmbeddingBatch(
            chunk_ids=chunk_ids,
            vectors=norm_vectors,
            dimension=768,
            model_id=config.document_model_id,
            model_revision=config.document_model_revision,
            config_fingerprint=self._config_fingerprint or config.fingerprint,
            normalized=True,
            batch_size=32,
            device="cpu",
        )

    def embed_query(self, query: str, config: EmbeddingConfig) -> QueryEmbedding:
        self._query_model = object()  # simulate model load
        vec = np.ones(768, dtype=np.float32)
        norm_vec = vec / np.linalg.norm(vec)
        return QueryEmbedding(
            query_text=query,
            vector=norm_vec,
            dimension=768,
            model_id=config.query_model_id,
            model_revision=config.query_model_revision,
            config_fingerprint=self._config_fingerprint or config.fingerprint,
            normalized=True,
        )


def _make_mock_reranker() -> MagicMock:
    """Create a mock MedCPTReranker that simulates lazy loading without Hugging Face."""
    mock_reranker = MagicMock(spec=MedCPTReranker)
    mock_reranker._initialized = False
    mock_reranker.model_id = "ncbi/MedCPT-Cross-Encoder"
    mock_reranker.model_revision = "main"
    mock_reranker.config_fingerprint = "mock_reranker_fp"

    def fake_rerank(
        query_text: str,
        candidates: Any,
        chunk_texts: Any,
        top_k: int = 10,
    ) -> Any:
        _ = (query_text, chunk_texts)
        mock_reranker._initialized = True
        from clinsearch.retrieval.models import RerankedCandidate

        return tuple(
            RerankedCandidate(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                rerank_score=1.0 - (rank * 0.1),
                rerank_rank=rank + 1,
                fusion_score=c.fusion_score,
                fusion_rank=c.fusion_rank,
                in_dense=c.in_dense,
                in_lexical=c.in_lexical,
                dense_score=c.dense_score,
                dense_rank=c.dense_rank,
                lexical_score=c.lexical_score,
                lexical_rank=c.lexical_rank,
            )
            for rank, c in enumerate(candidates[:top_k])
        )

    mock_reranker.rerank.side_effect = fake_rerank
    return mock_reranker


@pytest.fixture
def test_index_environment(tmp_path: Path) -> dict[str, Any]:
    """Fixture creating a verified snapshot and persistent index for app service tests."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"
    corpus = DocumentCorpus(corpus_dir=corpus_dir)

    doc1 = _create_test_document(
        "doc_01",
        "111111",
        "COVID-19 Paxlovid Efficacy",
        "Paxlovid nirmatrelvir ritonavir significantly reduces COVID-19 hospitalization.",
    )
    doc2 = _create_test_document(
        "doc_02",
        "222222",
        "Cardiovascular Outcomes",
        "Statins improve long-term outcomes in patients with atherosclerotic disease.",
    )
    corpus.add(doc1)
    corpus.add(doc2)
    manifest = corpus.create_snapshot("snap_01")

    embed_config = EmbeddingConfig(device="cpu")
    embedder = MockOfflineEmbedder(config_fingerprint=embed_config.fingerprint)

    build_persistent_index(
        corpus=corpus,
        snapshot_id="snap_01",
        output_dir=index_dir,
        index_id="test_idx_01",
        embedder=embedder,
    )

    settings = Settings(
        index_dir=index_dir,
        corpus_dir=corpus_dir,
        default_index_id="test_idx_01",
        generation_mode="real",
        device="cpu",
    )

    return {
        "corpus_dir": corpus_dir,
        "index_dir": index_dir,
        "index_id": "test_idx_01",
        "snapshot_id": "snap_01",
        "snapshot_digest": manifest.snapshot_digest,
        "settings": settings,
        "embed_config": embed_config,
    }
