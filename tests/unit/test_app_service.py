"""Unit tests for ClinSearchAppService and lazy model lifecycle."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from clinsearch.core.config import Settings
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig, QueryEmbedding
from clinsearch.data.indexing.builder import build_persistent_index
from clinsearch.data.indexing.exceptions import (
    IncompatibleIndexError,
    IndexIntegrityError,
    IndexNotFoundError,
)
from clinsearch.data.models import (
    AbstractSection,
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)
from clinsearch.generation.hf_provider import HuggingFaceChatGenerator
from clinsearch.generation.models import RagResponse
from clinsearch.reranking.medcpt_reranker import MedCPTReranker
from clinsearch.retrieval.models import RetrievalResult
from clinsearch.service.app_service import ClinSearchAppService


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

    def embed_chunks(self, chunks, config: EmbeddingConfig) -> EmbeddingBatch:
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


@pytest.fixture
def test_index_environment(tmp_path: Path):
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

    _ = build_persistent_index(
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


def _make_mock_reranker() -> MagicMock:
    """Create a mock MedCPTReranker that simulates lazy loading without Hugging Face."""
    mock_reranker = MagicMock(spec=MedCPTReranker)
    mock_reranker._initialized = False
    mock_reranker.model_id = "ncbi/MedCPT-Cross-Encoder"
    mock_reranker.model_revision = "main"
    mock_reranker.config_fingerprint = "mock_reranker_fp"

    def fake_rerank(query_text, candidates, chunk_texts, top_k=10):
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


class TestClinSearchAppService:
    """Test suite verifying ClinSearchAppService functionality and lazy model lifecycle."""

    def test_startup_zero_neural_models_loaded(self, test_index_environment):
        """Verify that constructing ClinSearchAppService loads zero neural model weights."""
        env = test_index_environment

        with (
            patch("transformers.AutoModel.from_pretrained") as mock_am,
            patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_clm,
            patch("transformers.AutoModelForSequenceClassification.from_pretrained") as mock_seq,
            patch("transformers.AutoTokenizer.from_pretrained") as mock_tok,
        ):
            app = ClinSearchAppService(
                index_id=env["index_id"],
                index_dir=env["index_dir"],
                settings=env["settings"],
                embedding_config=env["embed_config"],
            )

            # Assert transformers from_pretrained were NEVER called
            mock_am.assert_not_called()
            mock_clm.assert_not_called()
            mock_seq.assert_not_called()
            mock_tok.assert_not_called()

            stats = app.get_stats()
            assert stats.index_id == "test_idx_01"
            assert stats.corpus_snapshot_id == "snap_01"
            assert stats.total_chunks > 0
            assert stats.models_loaded == {
                "query_encoder": False,
                "cross_encoder": False,
                "generator": False,
            }

    def test_search_orchestration_lazy_loads_query_encoder_and_reranker(
        self, test_index_environment
    ):
        """Verify search orchestrates retrieval and lazily loads query encoder and reranker."""
        env = test_index_environment
        mock_embedder = MockOfflineEmbedder(config_fingerprint=env["embed_config"].fingerprint)
        mock_reranker = _make_mock_reranker()

        app = ClinSearchAppService(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
            embedder=mock_embedder,  # type: ignore[arg-type]
            embedding_config=env["embed_config"],
            reranker=mock_reranker,
        )

        assert app.get_stats().models_loaded["query_encoder"] is False
        assert app.get_stats().models_loaded["cross_encoder"] is False

        # Execute search
        result = app.search("Paxlovid efficacy", top_k=5)
        assert isinstance(result, RetrievalResult)
        assert len(result.candidates) > 0

        # Query encoder and reranker should now be marked as loaded
        stats = app.get_stats()
        assert stats.models_loaded["query_encoder"] is True
        assert stats.models_loaded["cross_encoder"] is True
        assert stats.models_loaded["generator"] is False

    def test_repeated_search_and_ask_are_served_from_cache(self, test_index_environment):
        """A repeated query skips retrieval but still reports its own id and original text."""
        env = test_index_environment
        embedder = MockOfflineEmbedder(config_fingerprint=env["embed_config"].fingerprint)
        app = ClinSearchAppService(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
            embedder=embedder,  # type: ignore[arg-type]
            embedding_config=env["embed_config"],
            reranker=_make_mock_reranker(),
        )

        first = app.search("Paxlovid efficacy", top_k=3, query_id="q_first")
        again = app.search("  paxlovid   EFFICACY ", top_k=3, query_id="q_second")
        assert again.query_id == "q_second"
        assert again.query_text == "  paxlovid   EFFICACY "
        assert [c.chunk_id for c in again.candidates] == [c.chunk_id for c in first.candidates]
        assert app._search_cache.hits == 1

        a1 = app.ask("What is the efficacy of Paxlovid?", top_k=3, mode="mock")
        a2 = app.ask("What is the efficacy of Paxlovid?", top_k=3, mode="mock", query_id="q_x")
        assert a2.query_id == "q_x"
        assert a2.answer == a1.answer
        assert app._answer_cache.hits == 1
        # different top_k is a different cache entry
        app.ask("What is the efficacy of Paxlovid?", top_k=4, mode="mock")
        assert app._answer_cache.hits == 1

    def test_ask_mock_mode_uses_mock_provider_and_does_not_load_qwen(self, test_index_environment):
        """Verify ask in mock mode uses MockGenerationProvider and NEVER loads Qwen."""
        env = test_index_environment
        mock_embedder = MockOfflineEmbedder(config_fingerprint=env["embed_config"].fingerprint)
        mock_reranker = _make_mock_reranker()

        # Mock HF generator to ensure it is NEVER initialized
        mock_generator = MagicMock(spec=HuggingFaceChatGenerator)
        mock_generator._initialized = False

        app = ClinSearchAppService(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
            embedder=mock_embedder,  # type: ignore[arg-type]
            embedding_config=env["embed_config"],
            reranker=mock_reranker,
            generator=mock_generator,
        )

        response = app.ask(
            "What is the efficacy of Paxlovid?",
            top_k=3,
            mode="mock",
        )

        assert isinstance(response, RagResponse)
        assert response.answer is not None
        assert mock_generator._ensure_initialized.call_count == 0
        assert app.get_stats().models_loaded["generator"] is False

    def test_ask_real_mode_lazy_loads_generator(self, test_index_environment):
        """Verify ask in real mode lazily initializes the real generator."""
        env = test_index_environment
        mock_embedder = MockOfflineEmbedder(config_fingerprint=env["embed_config"].fingerprint)
        mock_reranker = _make_mock_reranker()

        # Setup mock generator that simulates lazy initialization
        mock_generator = MagicMock(spec=HuggingFaceChatGenerator)
        mock_generator._initialized = False
        mock_generator.provider_id = "huggingface"
        mock_generator.model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        mock_generator.model_revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
        mock_generator.context_limit = 32768
        mock_generator.tokenizer = None

        from clinsearch.generation.protocols import GenerationOutput

        def fake_generate(prompt, config):
            _ = (prompt, config)
            mock_generator._initialized = True
            return GenerationOutput(
                raw_text='{"answer_text": "Paxlovid is effective.", "claims": []}',
                prompt_tokens=50,
                completion_tokens=20,
                latency_ms=15.0,
            )

        mock_generator.generate.side_effect = fake_generate

        app = ClinSearchAppService(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
            embedder=mock_embedder,  # type: ignore[arg-type]
            embedding_config=env["embed_config"],
            reranker=mock_reranker,
            generator=mock_generator,
            generation_mode="real",
        )

        assert app.get_stats().models_loaded["generator"] is False

        response = app.ask("Does Paxlovid work?", top_k=2)
        assert isinstance(response, RagResponse)
        assert app.get_stats().models_loaded["generator"] is True

    @pytest.mark.parametrize(("level", "expect_generator"), [("retrieval", False), ("all", True)])
    def test_warm_up_loads_requested_models(self, test_index_environment, level, expect_generator):
        """warm_up eagerly loads retrieval models, and the generator only for 'all'."""
        env = test_index_environment
        mock_reranker = _make_mock_reranker()
        mock_generator = MagicMock(spec=HuggingFaceChatGenerator)
        mock_generator._initialized = False

        app = ClinSearchAppService(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
            embedder=MockOfflineEmbedder(config_fingerprint=env["embed_config"].fingerprint),  # type: ignore[arg-type]
            embedding_config=env["embed_config"],
            reranker=mock_reranker,
            generator=mock_generator,
        )
        app.warm_up(level)

        mock_reranker._ensure_initialized.assert_called_once()
        assert mock_generator._ensure_initialized.called is expect_generator

    def test_mode_precedence(self, test_index_environment):
        """Verify mode precedence: per-call -> constructor -> settings."""
        env = test_index_environment
        mock_embedder = MockOfflineEmbedder(config_fingerprint=env["embed_config"].fingerprint)

        # Default settings is 'real'
        app1 = ClinSearchAppService(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
            embedder=mock_embedder,  # type: ignore[arg-type]
            embedding_config=env["embed_config"],
        )
        assert app1.generation_mode == "real"

        # Constructor override to 'mock'
        app2 = ClinSearchAppService(
            index_id=env["index_id"],
            index_dir=env["index_dir"],
            settings=env["settings"],
            generation_mode="mock",
            embedder=mock_embedder,  # type: ignore[arg-type]
            embedding_config=env["embed_config"],
        )
        assert app2.generation_mode == "mock"

    def test_missing_index_raises_typed_error(self, test_index_environment):
        """Verify attempting to load a missing index raises IndexNotFoundError."""
        env = test_index_environment
        with pytest.raises(IndexNotFoundError):
            ClinSearchAppService(
                index_id="non_existent_index",
                index_dir=env["index_dir"],
                settings=env["settings"],
                embedding_config=env["embed_config"],
            )

    def test_corrupt_index_raises_integrity_error(self, test_index_environment):
        """Verify index with corrupt manifest checksum raises IndexIntegrityError."""
        env = test_index_environment
        manifest_file = env["index_dir"] / env["index_id"] / "manifest.json"
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        data["artifact_checksums"]["dense.faiss"] = "0" * 64
        manifest_file.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(IndexIntegrityError):
            ClinSearchAppService(
                index_id=env["index_id"],
                index_dir=env["index_dir"],
                settings=env["settings"],
                embedding_config=env["embed_config"],
            )

    def test_incompatible_embedding_config_raises_error(self, test_index_environment):
        """Verify mismatching embedding fingerprint raises IncompatibleIndexError."""
        env = test_index_environment
        bad_config = EmbeddingConfig(dtype="float16")  # alters fingerprint!

        with pytest.raises(
            IncompatibleIndexError,
            match="does not match active embedding configuration",
        ):
            ClinSearchAppService(
                index_id=env["index_id"],
                index_dir=env["index_dir"],
                settings=env["settings"],
                embedding_config=bad_config,
            )
