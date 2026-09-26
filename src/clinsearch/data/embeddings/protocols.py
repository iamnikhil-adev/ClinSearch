"""Protocol interfaces for provider-independent biomedical vector embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from clinsearch.data.chunking.models import DocumentChunk
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig, QueryEmbedding


@runtime_checkable
class EmbeddingProviderProtocol(Protocol):
    """Provider-independent protocol for generating biomedical vector embeddings.

    Decouples callers from specific model implementations (e.g. MedCPT, fakes).
    """

    def embed_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        config: EmbeddingConfig,
    ) -> EmbeddingBatch:
        """Encode a sequence of document chunks into an EmbeddingBatch using an article encoder."""
        ...

    def embed_query(
        self,
        query: str,
        config: EmbeddingConfig,
    ) -> QueryEmbedding:
        """Encode a search query string into a QueryEmbedding using a query encoder."""
        ...
