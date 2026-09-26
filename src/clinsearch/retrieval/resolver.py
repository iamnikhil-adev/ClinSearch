"""Chunk text and metadata resolver implementations."""

from __future__ import annotations

from collections.abc import Sequence

from clinsearch.data.chunking.models import DocumentChunk
from clinsearch.retrieval.exceptions import ChunkResolutionError
from clinsearch.retrieval.protocols import ChunkRecord, ChunkResolverProtocol


class InMemoryChunkResolver:
    """In-memory dictionary resolver for chunk metadata and text payloads."""

    def __init__(self, records: dict[str, ChunkRecord] | None = None) -> None:
        self._records = dict(records) if records is not None else {}

    @classmethod
    def from_chunks(cls, chunks: Sequence[DocumentChunk]) -> InMemoryChunkResolver:
        """Construct an in-memory resolver from a sequence of DocumentChunk objects."""
        records: dict[str, ChunkRecord] = {}
        for chunk in chunks:
            records[chunk.chunk_id] = ChunkRecord(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                text=chunk.text,
            )
        return cls(records)

    def resolve(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        """Resolve a sequence of opaque chunk IDs to ChunkRecord instances.

        Args:
            chunk_ids: Sequence of chunk IDs to resolve.

        Returns:
            Dictionary mapping chunk_id to ChunkRecord.

        Raises:
            ChunkResolutionError: If any chunk_id is not present in the resolver.
        """
        resolved: dict[str, ChunkRecord] = {}
        missing: list[str] = []

        for cid in chunk_ids:
            record = self._records.get(cid)
            if record is None:
                missing.append(cid)
            else:
                resolved[cid] = record

        if missing:
            raise ChunkResolutionError(
                f"Failed to resolve {len(missing)} chunk(s): {missing[:5]}"
                + ("..." if len(missing) > 5 else "")
            )

        return resolved


# Verify interface conformance at module load
_resolver_check: ChunkResolverProtocol = InMemoryChunkResolver({})
