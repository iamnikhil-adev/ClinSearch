"""Unit tests for PersistentChunkResolver."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clinsearch.retrieval.exceptions import ChunkResolutionError
from clinsearch.retrieval.persistent_resolver import PersistentChunkResolver
from clinsearch.retrieval.protocols import ChunkRecord


class TestPersistentChunkResolver:
    """Test suite verifying PersistentChunkResolver behavior."""

    def test_init_and_lookup(self) -> None:
        rec1 = ChunkRecord(chunk_id="c1", document_id="d1", text="Text 1")
        rec2 = ChunkRecord(chunk_id="c2", document_id="d1", text="Text 2")
        resolver = PersistentChunkResolver({"c1": rec1, "c2": rec2})

        assert len(resolver) == 2
        assert "c1" in resolver
        assert "c3" not in resolver

        res = resolver.resolve(["c1", "c2"])
        assert len(res) == 2
        assert res["c1"].text == "Text 1"
        assert res["c2"].document_id == "d1"

    def test_from_records_success(self) -> None:
        records = [
            ChunkRecord(chunk_id="c1", document_id="d1", text="Text 1"),
            ChunkRecord(chunk_id="c2", document_id="d2", text="Text 2"),
        ]
        resolver = PersistentChunkResolver.from_records(records)
        assert len(resolver) == 2
        assert resolver.resolve(["c1"])["c1"].text == "Text 1"

    def test_from_records_duplicate_raises(self) -> None:
        records = [
            ChunkRecord(chunk_id="c1", document_id="d1", text="Text 1"),
            ChunkRecord(chunk_id="c1", document_id="d2", text="Text 2 duplicate"),
        ]
        with pytest.raises(ValueError, match="Duplicate chunk_id detected"):
            PersistentChunkResolver.from_records(records)

    def test_from_chunks_file_success(self, tmp_path: Path) -> None:
        chunks_file = tmp_path / "chunks.jsonl"
        lines = [
            json.dumps({"chunk_id": "c1", "document_id": "d1", "text": "Payload 1"}),
            json.dumps({"chunk_id": "c2", "document_id": "d1", "text": "Payload 2"}),
        ]
        chunks_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        resolver = PersistentChunkResolver.from_chunks_file(chunks_file)
        assert len(resolver) == 2
        resolved = resolver.resolve(["c2", "c1"])
        assert resolved["c1"].text == "Payload 1"
        assert resolved["c2"].text == "Payload 2"

    def test_from_chunks_file_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            PersistentChunkResolver.from_chunks_file(tmp_path / "missing.jsonl")

    def test_from_chunks_file_malformed_json_raises(self, tmp_path: Path) -> None:
        chunks_file = tmp_path / "corrupt.jsonl"
        chunks_file.write_text("invalid json{{{\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Malformed chunk record"):
            PersistentChunkResolver.from_chunks_file(chunks_file)

    def test_from_chunks_file_duplicate_chunk_id_raises(self, tmp_path: Path) -> None:
        chunks_file = tmp_path / "duplicate.jsonl"
        lines = [
            json.dumps({"chunk_id": "c1", "document_id": "d1", "text": "First"}),
            json.dumps({"chunk_id": "c1", "document_id": "d1", "text": "Second duplicate"}),
        ]
        chunks_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Duplicate chunk_id 'c1' encountered"):
            PersistentChunkResolver.from_chunks_file(chunks_file)

    def test_resolve_missing_chunk_raises_typed_error(self) -> None:
        rec1 = ChunkRecord(chunk_id="c1", document_id="d1", text="Text 1")
        resolver = PersistentChunkResolver({"c1": rec1})

        with pytest.raises(ChunkResolutionError, match="Failed to resolve 1 chunk"):
            resolver.resolve(["c1", "missing_id"])
