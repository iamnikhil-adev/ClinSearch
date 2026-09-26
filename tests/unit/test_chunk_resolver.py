"""Unit tests for chunk text and metadata resolution."""

from __future__ import annotations

import pytest

from clinsearch.data.chunking.models import ChunkMetadata, DocumentChunk
from clinsearch.retrieval.exceptions import ChunkResolutionError
from clinsearch.retrieval.protocols import ChunkRecord
from clinsearch.retrieval.resolver import InMemoryChunkResolver


def _make_chunk(cid: str, doc_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        document_id=doc_id,
        chunk_index=0,
        text=text,
        character_count=len(text),
        word_count=len(text.split()),
        estimated_token_count=max(1, len(text) // 4),
        chunker_version="v1.0.0_test",
        metadata=ChunkMetadata(),
    )


class TestInMemoryChunkResolver:
    """Tests for InMemoryChunkResolver."""

    def test_resolve_success(self):
        records = {
            "chunk_1": ChunkRecord(chunk_id="chunk_1", document_id="doc_1", text="Text 1"),
            "chunk_2": ChunkRecord(chunk_id="chunk_2", document_id="doc_2", text="Text 2"),
        }
        resolver = InMemoryChunkResolver(records)

        resolved = resolver.resolve(["chunk_1", "chunk_2"])
        assert len(resolved) == 2
        assert resolved["chunk_1"].document_id == "doc_1"
        assert resolved["chunk_1"].text == "Text 1"
        assert resolved["chunk_2"].document_id == "doc_2"
        assert resolved["chunk_2"].text == "Text 2"

    def test_from_chunks(self):
        c1 = _make_chunk("c1", "d1", "clinical text 1")
        c2 = _make_chunk("c2", "d2", "clinical text 2")
        resolver = InMemoryChunkResolver.from_chunks([c1, c2])

        resolved = resolver.resolve(["c1", "c2"])
        assert resolved["c1"].document_id == "d1"
        assert resolved["c1"].text == "clinical text 1"
        assert resolved["c2"].document_id == "d2"
        assert resolved["c2"].text == "clinical text 2"

    def test_missing_chunk_raises_resolution_error(self):
        records = {
            "chunk_1": ChunkRecord(chunk_id="chunk_1", document_id="doc_1", text="Text 1"),
        }
        resolver = InMemoryChunkResolver(records)

        with pytest.raises(ChunkResolutionError, match="Failed to resolve"):
            resolver.resolve(["chunk_1", "chunk_nonexistent"])

    def test_empty_query_returns_empty(self):
        resolver = InMemoryChunkResolver({})
        assert resolver.resolve([]) == {}
