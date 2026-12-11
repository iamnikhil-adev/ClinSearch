"""ClinSearch application service orchestration facade."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Literal

import torch

from clinsearch import __version__
from clinsearch.core.config import Settings, get_settings
from clinsearch.data.embeddings.medcpt import MedCPTEmbedder
from clinsearch.data.embeddings.models import EmbeddingConfig, QueryEmbedding
from clinsearch.data.embeddings.service import EmbeddingService
from clinsearch.data.indexing.exceptions import IncompatibleIndexError
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.service import HybridIndexService
from clinsearch.generation.gemini_provider import GeminiGenerationProvider
from clinsearch.generation.hf_provider import HuggingFaceChatGenerator
from clinsearch.generation.mock_provider import ExtractiveMockProvider
from clinsearch.generation.models import RagResponse
from clinsearch.generation.pipeline import RagPipeline
from clinsearch.generation.protocols import GenerationProviderProtocol
from clinsearch.reranking.medcpt_reranker import MedCPTReranker
from clinsearch.reranking.models import RerankerConfig
from clinsearch.retrieval.models import RetrievalResult
from clinsearch.retrieval.pipeline import RetrievalPipeline
from clinsearch.retrieval.protocols import ChunkResolverProtocol
from clinsearch.retrieval.synonyms import expand_query
from clinsearch.service.cache import TTLCache
from clinsearch.service.models import ApplicationStats


def resolve_runtime_device(configured_device: str) -> Literal["cpu", "cuda"]:
    """Resolve configured device (auto/cpu/cuda) to authoritative execution device."""
    if configured_device == "cpu":
        return "cpu"
    if configured_device == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


class ClinSearchAppService:
    """Orchestration facade unifying indexing, retrieval, reranking, and evidence-grounded RAG.

    Guarantees:
    - Verified index loading and chunk alignment at startup.
    - Zero neural weight loading during instantiation (lazy model lifecycle).
    - Thread-safe lazy model initialization under concurrent access.
    - Preserves snapshot-bound provenance.
    - Deterministic mode selection: per-call -> constructor override -> settings.generation_mode.
    """

    def __init__(
        self,
        index_id: str | None = None,
        index_dir: Path | None = None,
        generation_mode: Literal["real", "mock"] | None = None,
        settings: Settings | None = None,
        embedder: MedCPTEmbedder | None = None,
        embedding_config: EmbeddingConfig | None = None,
        reranker: MedCPTReranker | None = None,
        generator: GenerationProviderProtocol | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._index_dir = Path(index_dir) if index_dir is not None else self._settings.index_dir
        self._index_id = index_id if index_id is not None else self._settings.default_index_id
        self._generation_mode: Literal["real", "mock"] = (
            generation_mode if generation_mode is not None else self._settings.generation_mode
        )
        self._resolved_device: Literal["cpu", "cuda"] = resolve_runtime_device(
            self._settings.device
        )

        # Thread synchronization primitives for lazy model initialization
        self._query_encoder_lock = threading.Lock()
        self._cross_encoder_lock = threading.Lock()
        self._generator_lock = threading.Lock()
        # Real-mode generation saturates the CPU, so only one runs at a time; others queue.
        self._real_generation_slot = threading.Semaphore(1)

        # Repeated queries are common (demos, example chips); cache them. Results are
        # immutable models, so sharing them between requests is safe.
        self._embedding_cache: TTLCache[QueryEmbedding] = TTLCache(512, 3600.0)
        self._search_cache: TTLCache[RetrievalResult] = TTLCache(256, 900.0)
        self._answer_cache: TTLCache[RagResponse] = TTLCache(128, 900.0)

        # 1. Load and verify index artifacts via IndexRepository
        self._repo = IndexRepository(base_path=self._index_dir)
        (
            self._dense_index,
            self._lexical_index,
            self._manifest,
            self._resolver,
        ) = self._repo.load_with_resolver(self._index_id)

        self._index_service = HybridIndexService(repository=self._repo)

        # 2. Embedding configuration and compatibility validation
        self._embedding_config = embedding_config or EmbeddingConfig(device=self._resolved_device)
        if self._manifest.embedding_fingerprint != self._embedding_config.fingerprint:
            raise IncompatibleIndexError(
                f"Index embedding fingerprint '{self._manifest.embedding_fingerprint}' "
                f"does not match active embedding configuration "
                f"'{self._embedding_config.fingerprint}'."
            )

        # 3. Initialize uninstantiated / lazy adapters (ZERO neural weights loaded)
        self._embedder = embedder or MedCPTEmbedder()
        self._embedding_service = EmbeddingService(
            provider=self._embedder,
            config=self._embedding_config,
        )

        self._reranker = reranker or MedCPTReranker(
            config=RerankerConfig(device=self._resolved_device)
        )
        # Any: the generator is either the local HF model or a hosted API provider; lazy-load
        # hooks are probed with hasattr rather than declared on the protocol.
        self._generator: Any
        if generator is not None:
            self._generator = generator
        elif self._settings.gemini_api_key is not None:
            self._generator = GeminiGenerationProvider(
                api_key=self._settings.gemini_api_key.get_secret_value(),
                model=self._settings.gemini_model,
            )
        else:
            self._generator = HuggingFaceChatGenerator(device=self._resolved_device)

        # 4. Wire RetrievalPipeline
        self._retrieval_pipeline = RetrievalPipeline(
            index_service=self._index_service,
            resolver=self._resolver,
            reranker=self._reranker,
        )

    @property
    def version(self) -> str:
        return __version__

    @property
    def index_id(self) -> str:
        return self._index_id

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    @property
    def generation_mode(self) -> Literal["real", "mock"]:
        return self._generation_mode

    @property
    def resolved_device(self) -> Literal["cpu", "cuda"]:
        return self._resolved_device

    @property
    def resolver(self) -> ChunkResolverProtocol:
        return self._resolver

    def _is_query_encoder_loaded(self) -> bool:
        if hasattr(self._embedder, "_query_model"):
            return self._embedder._query_model is not None
        return False

    def _is_cross_encoder_loaded(self) -> bool:
        if hasattr(self._reranker, "_initialized"):
            return bool(self._reranker._initialized)
        return False

    def _is_generator_loaded(self) -> bool:
        if hasattr(self._generator, "_initialized"):
            return bool(self._generator._initialized)
        return False

    def _ensure_query_encoder(self) -> None:
        """Thread-safely ensure query encoder neural weights are initialized."""
        if not self._is_query_encoder_loaded():
            with self._query_encoder_lock:
                if not self._is_query_encoder_loaded():
                    if hasattr(self._embedder, "_load_query_encoder") and callable(
                        self._embedder._load_query_encoder
                    ):
                        self._embedder._load_query_encoder(self._embedding_config)
                    elif hasattr(self._embedder, "_ensure_initialized") and callable(
                        self._embedder._ensure_initialized
                    ):
                        self._embedder._ensure_initialized()

    def _ensure_cross_encoder(self) -> None:
        """Thread-safely ensure cross-encoder reranker weights are initialized."""
        if not self._is_cross_encoder_loaded():
            with self._cross_encoder_lock:
                if (
                    not self._is_cross_encoder_loaded()
                    and hasattr(self._reranker, "_ensure_initialized")
                    and callable(self._reranker._ensure_initialized)
                ):
                    self._reranker._ensure_initialized()

    def _ensure_generator(self, provider: GenerationProviderProtocol) -> None:
        """Thread-safely ensure real generator weights are initialized."""
        if provider is self._generator and not self._is_generator_loaded():
            with self._generator_lock:
                if (
                    not self._is_generator_loaded()
                    and hasattr(self._generator, "_ensure_initialized")
                    and callable(self._generator._ensure_initialized)
                ):
                    self._generator._ensure_initialized()

    def warm_up(self, level: Literal["retrieval", "all"] = "retrieval") -> None:
        """Eagerly load model weights ahead of the first request.

        'retrieval' loads the query encoder and cross-encoder used by every search and answer;
        'all' also loads the real-mode generator. Safe to call concurrently with requests.
        """
        self._ensure_query_encoder()
        self._ensure_cross_encoder()
        if level == "all":
            self._ensure_generator(self._generator)

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().split())

    def _embed_cached(self, text: str) -> QueryEmbedding:
        key = self._normalize(text)
        cached = self._embedding_cache.get(key)
        if cached is not None:
            return cached
        embedding = self._embedding_service.embed_query(expand_query(text))
        self._embedding_cache.put(key, embedding)
        return embedding

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        query_id: str | None = None,
    ) -> RetrievalResult:
        """Execute multi-stage hybrid search with cross-encoder reranking.

        Args:
            query_text: Raw biomedical search query.
            top_k: Number of ranked candidates to return.
            query_id: Optional query identifier (auto-generated if omitted).

        Returns:
            Authoritative RetrievalResult model.
        """
        qid = query_id or f"q_{uuid.uuid4().hex[:12]}"
        cache_key = (self._normalize(query_text), top_k)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(update={"query_id": qid, "query_text": query_text})
        self._ensure_query_encoder()
        self._ensure_cross_encoder()
        # Brand names are expanded to generic names for retrieval (see retrieval.synonyms);
        # the result reports the query exactly as the user typed it.
        query_embedding = self._embed_cached(query_text)
        result = self._retrieval_pipeline.retrieve(
            query_id=qid,
            query=query_embedding,
            dense_index=self._dense_index,
            lexical_index=self._lexical_index,
            manifest=self._manifest,
            top_k=top_k,
        )
        self._search_cache.put(cache_key, result)
        return result.model_copy(update={"query_text": query_text})

    def ask(
        self,
        question: str,
        top_k: int = 5,
        query_id: str | None = None,
        mode: Literal["real", "mock"] | None = None,
    ) -> RagResponse:
        """Execute evidence-grounded biomedical RAG question answering.

        Args:
            question: Biomedical question.
            top_k: Number of evidence candidates to retrieve.
            query_id: Optional query identifier (auto-generated if omitted).
            mode: Override generation mode ('real' or 'mock').

        Returns:
            Authoritative RagResponse model.
        """
        effective_mode: Literal["real", "mock"] = mode or self._generation_mode
        qid = query_id or f"q_{uuid.uuid4().hex[:12]}"

        # Select generation provider based on effective mode
        provider: GenerationProviderProtocol = (
            ExtractiveMockProvider() if effective_mode == "mock" else self._generator
        )

        cache_key = (self._normalize(question), top_k, effective_mode)
        cached_answer = self._answer_cache.get(cache_key)
        if cached_answer is not None:
            return cached_answer.model_copy(update={"query_id": qid, "question": question})

        self._ensure_query_encoder()
        self._ensure_cross_encoder()
        self._ensure_generator(provider)

        rag_pipeline = RagPipeline(
            retrieval_pipeline=self._retrieval_pipeline,
            chunk_resolver=self._resolver,
            provider=provider,
        )

        # Retrieval and generation see brand names expanded to generic names; the response
        # reports the question exactly as the user asked it.
        query_embedding = self._embed_cached(question)
        if effective_mode == "real":
            with self._real_generation_slot:
                response = self._generate(rag_pipeline, qid, query_embedding, top_k)
        else:
            response = self._generate(rag_pipeline, qid, query_embedding, top_k)
        self._answer_cache.put(cache_key, response)
        return response.model_copy(update={"question": question})

    def _generate(
        self,
        rag_pipeline: RagPipeline,
        qid: str,
        query_embedding: QueryEmbedding,
        top_k: int,
    ) -> RagResponse:
        return rag_pipeline.generate_answer(
            query_id=qid,
            query=query_embedding,
            dense_index=self._dense_index,
            lexical_index=self._lexical_index,
            manifest=self._manifest,
            top_k=top_k,
        )

    def get_stats(self) -> ApplicationStats:
        """Return runtime observability statistics without loading neural weights."""
        return ApplicationStats(
            app_name=self._settings.app_name,
            version=__version__,
            environment=self._settings.env,
            index_id=self._index_id,
            corpus_snapshot_id=self._manifest.corpus_snapshot_id,
            corpus_snapshot_digest=self._manifest.corpus_snapshot_digest,
            total_chunks=len(self._resolver),
            models_loaded={
                "query_encoder": self._is_query_encoder_loaded(),
                "cross_encoder": self._is_cross_encoder_loaded(),
                "generator": self._is_generator_loaded(),
            },
            generation_mode=self._generation_mode,
            device=self._resolved_device,
        )
