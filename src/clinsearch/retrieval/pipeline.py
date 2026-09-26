"""Orchestration pipeline for multi-stage biomedical retrieval and reranking."""

from __future__ import annotations

import time
from datetime import UTC, datetime

from clinsearch.data.embeddings.models import QueryEmbedding
from clinsearch.data.indexing.dense import FaissDenseIndex
from clinsearch.data.indexing.lexical import BM25LexicalIndex
from clinsearch.data.indexing.models import IndexManifest
from clinsearch.data.indexing.service import HybridIndexService
from clinsearch.reranking.protocols import RerankerProtocol
from clinsearch.retrieval.exceptions import IncompatibleQueryError
from clinsearch.retrieval.fusion import fuse_candidates, unify_candidates
from clinsearch.retrieval.models import (
    FusedCandidate,
    RerankedCandidate,
    RetrievalConfig,
    RetrievalResult,
)
from clinsearch.retrieval.protocols import ChunkResolverProtocol


class RetrievalPipeline:
    """Multi-stage biomedical retrieval pipeline orchestrating candidate generation,
    fusion, chunk text resolution, and cross-encoder reranking.
    """

    def __init__(
        self,
        index_service: HybridIndexService,
        resolver: ChunkResolverProtocol,
        config: RetrievalConfig | None = None,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self._index_service = index_service
        self._resolver = resolver
        self._config = config or RetrievalConfig()
        self._reranker = reranker

    @property
    def config(self) -> RetrievalConfig:
        return self._config

    def retrieve(
        self,
        query_id: str,
        query: QueryEmbedding,
        dense_index: FaissDenseIndex,
        lexical_index: BM25LexicalIndex,
        manifest: IndexManifest,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Execute multi-stage retrieval for an explicit query.

        Args:
            query_id: Explicit benchmark or request query identifier.
            query: Authoritative QueryEmbedding object.
            dense_index: FAISS dense index.
            lexical_index: BM25 lexical index.
            manifest: Index manifest containing embedding fingerprint provenance.
            top_k: Override for final_top_k if specified.

        Returns:
            RetrievalResult containing ranked candidates and stage latencies.

        Raises:
            IncompatibleQueryError: If query fingerprint mismatches index manifest.
            ValueError: If query_id is empty or top_k <= 0.
        """
        if not query_id or not query_id.strip():
            raise ValueError("query_id must be a non-empty string.")

        final_limit = top_k if top_k is not None else self._config.final_top_k
        if final_limit <= 0:
            raise ValueError("top_k must be >= 1.")

        # Validate query provenance at pipeline boundary
        if query.config_fingerprint != manifest.embedding_fingerprint:
            raise IncompatibleQueryError(
                f"Query embedding fingerprint '{query.config_fingerprint}' does not "
                f"match index embedding fingerprint '{manifest.embedding_fingerprint}'."
            )

        start_total = time.perf_counter()
        latencies: dict[str, float] = {}

        # ---------------------------------------------------------
        # Stages A & B: Candidate Generation (Dense + Lexical)
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        dense_candidates = dense_index.search(
            query=query,
            top_k=self._config.dense_top_k,
        )
        latencies["dense_latency_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lexical_candidates = lexical_index.search(
            query_text=query.query_text,
            top_k=self._config.lexical_top_k,
        )
        latencies["lexical_latency_ms"] = (time.perf_counter() - t0) * 1000.0

        # If both candidate sets are empty, return empty result immediately
        if not dense_candidates and not lexical_candidates:
            latencies["fusion_latency_ms"] = 0.0
            latencies["rerank_latency_ms"] = 0.0
            latencies["total_latency_ms"] = (time.perf_counter() - start_total) * 1000.0
            return RetrievalResult(
                query_id=query_id,
                query_text=query.query_text,
                query_config_fingerprint=query.config_fingerprint,
                index_id=manifest.index_id,
                fusion_strategy=self._config.fusion_strategy.value,
                reranker_model_id=self._reranker.model_id if self._reranker else None,
                reranker_model_revision=self._reranker.model_revision if self._reranker else None,
                reranker_config_fingerprint=(
                    self._reranker.config_fingerprint if self._reranker else None
                ),
                candidates=(),
                stage_latencies_ms=latencies,
                created_at=datetime.now(UTC),
            )

        # ---------------------------------------------------------
        # Stage C: Candidate Union & Deterministic Deduplication
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        unified = unify_candidates(
            dense_candidates=dense_candidates,
            lexical_candidates=lexical_candidates,
            resolver=self._resolver,
        )

        # ---------------------------------------------------------
        # Stage D: Candidate Score Fusion
        # ---------------------------------------------------------
        fused = fuse_candidates(
            unified_candidates=unified,
            strategy=self._config.fusion_strategy,
            rrf_k=self._config.rrf_k,
            top_k=self._config.fusion_top_k,
        )
        latencies["fusion_latency_ms"] = (time.perf_counter() - t0) * 1000.0

        # ---------------------------------------------------------
        # Stage E: Cross-Encoder Reranking (Optional)
        # ---------------------------------------------------------
        candidates: tuple[RerankedCandidate | FusedCandidate, ...] = fused
        latencies["rerank_latency_ms"] = 0.0

        if self._config.use_reranker and self._reranker is not None and fused:
            t0 = time.perf_counter()
            # Select top rerank_top_k fused candidates to rerank
            to_rerank = fused[: self._config.rerank_top_k]
            chunk_ids_to_rerank = [c.chunk_id for c in to_rerank]

            # Resolve text payloads for candidates to rerank
            records = self._resolver.resolve(chunk_ids_to_rerank)
            chunk_texts = {cid: rec.text for cid, rec in records.items()}

            reranked = self._reranker.rerank(
                query_text=query.query_text,
                candidates=to_rerank,
                chunk_texts=chunk_texts,
                top_k=final_limit,
            )
            candidates = reranked
            latencies["rerank_latency_ms"] = (time.perf_counter() - t0) * 1000.0
        else:
            # Truncate fused candidates to final_limit if not reranked
            candidates = fused[:final_limit]

        latencies["total_latency_ms"] = (time.perf_counter() - start_total) * 1000.0

        return RetrievalResult(
            query_id=query_id,
            query_text=query.query_text,
            query_config_fingerprint=query.config_fingerprint,
            index_id=manifest.index_id,
            fusion_strategy=self._config.fusion_strategy.value,
            reranker_model_id=(
                self._reranker.model_id if (self._config.use_reranker and self._reranker) else None
            ),
            reranker_model_revision=(
                self._reranker.model_revision
                if (self._config.use_reranker and self._reranker)
                else None
            ),
            reranker_config_fingerprint=(
                self._reranker.config_fingerprint
                if (self._config.use_reranker and self._reranker)
                else None
            ),
            candidates=candidates,
            stage_latencies_ms=latencies,
            created_at=datetime.now(UTC),
        )
