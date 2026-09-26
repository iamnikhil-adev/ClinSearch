"""Unit tests for corpus path utilities (collision safety, Windows safety, and determinism)."""

from __future__ import annotations

import pytest

from clinsearch.data.corpus._path_utils import (
    document_id_to_relative_path,
    relative_path_to_document_id,
)


class TestDocumentIdToRelativePath:
    """Tests for document_id to filesystem path derivation."""

    def test_slash_vs_underscore_distinction(self) -> None:
        """Verify that slash and underscore in document IDs produce distinct paths."""
        path_slash = document_id_to_relative_path("clinsearch:doi:10.1000/182")
        path_underscore = document_id_to_relative_path("clinsearch:doi:10.1000_182")

        assert path_slash != path_underscore
        assert "%2F" in path_slash.name
        assert "%2F" not in path_underscore.name

    def test_case_only_distinction_on_windows(self) -> None:
        """Verify that IDs differing only in casing produce distinct filenames via hash suffix."""
        path_upper = document_id_to_relative_path("clinsearch:provider:REPO:doc1")
        path_lower = document_id_to_relative_path("clinsearch:provider:repo:doc1")

        # Filenames must be strictly different (not just differing by letter case)
        assert path_upper.name != path_lower.name
        assert path_upper.name.lower() != path_lower.name.lower()

    def test_windows_reserved_characters_escaped(self) -> None:
        """Verify that all Windows-reserved characters are safely percent-encoded."""
        reserved_id = 'clinsearch:test:<foo>:"bar"/\\|?*'
        path = document_id_to_relative_path(reserved_id)

        # Path filename must not contain illegal Windows characters
        for char in ("<", ">", ":", '"', "\\", "|", "?", "*"):
            assert char not in path.name

    def test_long_document_ids_truncated_with_safe_length(self) -> None:
        """Verify that excessively long document IDs produce safe-length paths."""
        long_id = "clinsearch:custom:" + "a" * 300
        path = document_id_to_relative_path(long_id)

        # Filename should be within 143 characters (< 255 OS limit)
        assert len(path.name) <= 145
        assert path.name.endswith(".json")
        assert len(path.parts) == 2  # shard / filename

    def test_empty_or_whitespace_raises(self) -> None:
        """Verify that empty or whitespace-only document IDs raise ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            document_id_to_relative_path("")
        with pytest.raises(ValueError, match="must not be empty"):
            document_id_to_relative_path("   \n\t")

    def test_deterministic_paths(self) -> None:
        """Verify path derivation is deterministic across multiple invocations."""
        doc_id = "clinsearch:pmid:12345678"
        path1 = document_id_to_relative_path(doc_id)
        path2 = document_id_to_relative_path(doc_id)
        assert path1 == path2


class TestRelativePathToDocumentId:
    """Tests for relative path decoding and reversibility."""

    def test_standard_length_reversibility(self) -> None:
        """Verify that standard-length document IDs can be decoded back from path."""
        doc_id = "clinsearch:doi:10.1000/182"
        rel_path = document_id_to_relative_path(doc_id)
        decoded = relative_path_to_document_id(rel_path)
        assert decoded == doc_id

    def test_truncated_long_id_returns_none(self) -> None:
        """Verify that truncated long IDs return None because the stem was capped."""
        long_id = "clinsearch:custom:" + "x" * 200
        rel_path = document_id_to_relative_path(long_id)
        decoded = relative_path_to_document_id(rel_path)
        assert decoded is None

    def test_invalid_path_returns_none(self) -> None:
        """Verify invalid path structures return None."""
        assert relative_path_to_document_id("not_json.txt") is None
        assert relative_path_to_document_id("00/invalid_file.json") is None
        assert relative_path_to_document_id("00/foo__short.json") is None
