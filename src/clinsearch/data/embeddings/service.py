"""Domain service orchestrating biomedical document and query embeddings."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from clinsearch.data.chunking.models import DocumentChunk
from clinsearch.data.embeddings.exceptions import DuplicateChunkIdError
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig, QueryEmbedding
from clinsearch.data.embeddings.protocols import EmbeddingProviderProtocol


class EmbeddingService:
    """Orchestrates biomedical text embedding across document chunks and search queries.

    Guarantees:
    - embed_query(...) always routes through the provider's Query Encoder.
    - embed_chunks(...) always routes through the provider's Article/Document Encoder.
    - Preserves input order of document chunks without sorting or deduplication.
    - Deterministically rejects duplicate chunk IDs before generating embeddings.
    - Note: The API makes encoder selection explicit, but Python cannot semantically
      distinguish arbitrary text supplied by a caller.
    """

    def __init__(
        self,
        provider: EmbeddingProviderProtocol,
        config: EmbeddingConfig | None = None,
    ) -> None:
        self._provider = provider
        self._config = config or EmbeddingConfig()

    @property
    def config(self) -> EmbeddingConfig:
        """The active embedding configuration."""
        return self._config

    @property
    def provider(self) -> EmbeddingProviderProtocol:
        """The active embedding provider adapter."""
        return self._provider

    def embed_chunks(self, chunks: Sequence[DocumentChunk]) -> EmbeddingBatch:
        """Embed an ordered sequence of document chunks into an EmbeddingBatch.

        Parameters
        ----------
        chunks : Sequence[DocumentChunk]
            Ordered sequence of chunks from M2.2.

        Returns
        -------
        EmbeddingBatch
            Batched embedding vectors aligned 1-to-1 with input chunks.

        Raises
        ------
        DuplicateChunkIdError
            If duplicate chunk IDs are present in the input.
        """
        # 1. Handle empty input
        if not chunks:
            return EmbeddingBatch(
                chunk_ids=(),
                vectors=np.empty((0, 768), dtype=np.float32),
                dimension=768,
                model_id=self._config.document_model_id,
                model_revision=self._config.document_model_revision,
                config_fingerprint=self._config.fingerprint,
                normalized=self._config.normalize_embeddings,
                batch_size=self._config.batch_size,
                device=self._config.device,
            )

        # 2. Enforce duplicate chunk ID rejection
        seen_ids: set[str] = set()
        for c in chunks:
            if c.chunk_id in seen_ids:
                raise DuplicateChunkIdError(
                    f"Duplicate chunk_id rejected in embed_chunks: '{c.chunk_id}'"
                )
            seen_ids.add(c.chunk_id)

        # 3. Route to provider
        return self._provider.embed_chunks(chunks=chunks, config=self._config)

    def embed_query(self, query: str) -> QueryEmbedding:
        """Embed a search query string into a single QueryEmbedding.

        Parameters
        ----------
        query : str
            Raw biomedical search query.

        Returns
        -------
        QueryEmbedding
            Validated query vector representation.

        Raises
        ------
        ValueError
            If query is empty or whitespace-only.
        """
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query string cannot be empty or whitespace-only.")

        return self._provider.embed_query(query=clean_query, config=self._config)
