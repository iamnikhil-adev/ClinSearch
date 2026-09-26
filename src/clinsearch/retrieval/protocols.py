"""Protocols and interfaces for the retrieval layer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from clinsearch.data.models.supporting import BaseDomainModel


class ChunkRecord(BaseDomainModel):
    """Resolved metadata and text payload for an opaque chunk identifier."""

    chunk_id: str
    document_id: str
    text: str


@runtime_checkable
class ChunkResolverProtocol(Protocol):
    """Protocol for resolving opaque chunk identifiers to document IDs and text."""

    def resolve(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        """Resolve a sequence of chunk IDs into their ChunkRecord mappings.

        Args:
            chunk_ids: Ordered sequence of opaque chunk IDs.

        Returns:
            Dictionary mapping chunk_id to its resolved ChunkRecord.

        Raises:
            ChunkResolutionError: If any requested chunk_id cannot be resolved.
        """
        ...
