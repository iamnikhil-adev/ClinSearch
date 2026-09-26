"""Protocol definitions for the reranking layer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from clinsearch.retrieval.models import FusedCandidate, RerankedCandidate


@runtime_checkable
class RerankerProtocol(Protocol):
    """Abstract interface for candidate rerankers."""

    @property
    def model_id(self) -> str:
        """Hugging Face model repository identifier."""
        ...

    @property
    def model_revision(self) -> str:
        """Exact immutable commit SHA of the loaded model."""
        ...

    @property
    def config_fingerprint(self) -> str:
        """16-character semantic configuration fingerprint."""
        ...

    def rerank(
        self,
        query_text: str,
        candidates: Sequence[FusedCandidate],
        chunk_texts: dict[str, str],
        top_k: int,
    ) -> tuple[RerankedCandidate, ...]:
        """Rerank candidates using cross-encoder relevance scoring.

        Args:
            query_text: Raw query text.
            candidates: Pre-filtered fused candidates to rerank.
            chunk_texts: Mapping of chunk_id to chunk text content.
            top_k: Number of reranked candidates to return.

        Returns:
            Ordered tuple of RerankedCandidate instances with 1-based ranks.
        """
        ...
