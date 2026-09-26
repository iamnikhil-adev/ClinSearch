"""Unit tests for canonical serialization, hashing, and snapshot digest computation."""

from __future__ import annotations

import hashlib
import json

from clinsearch.data.corpus._serialization import (
    compute_document_content_hash,
    compute_snapshot_digest,
    normalize_source_raw_hashes,
    serialize_canonical_document,
)
from clinsearch.data.corpus.models import ManifestDocumentEntry
from clinsearch.data.models import (
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)


def _make_sample_doc(doc_id: str, title: str = "Test Title") -> BiomedicalDocument:
    return BiomedicalDocument(
        document_id=doc_id,
        identifiers=DocumentIdentifiers(pmid="12345678"),
        title=title,
        publication_date=PublicationDate(year=2024),
        provenance=Provenance(source="pubmed"),
    )


class TestCanonicalSerialization:
    """Tests for byte-level canonical document serialization."""

    def test_canonical_serialization_determinism(self) -> None:
        """Verify identical byte output regardless of internal dictionary manipulation."""
        doc = _make_sample_doc("clinsearch:pmid:12345678")
        bytes1 = serialize_canonical_document(doc)
        bytes2 = serialize_canonical_document(doc)

        assert bytes1 == bytes2
        assert isinstance(bytes1, bytes)

        # Confirm valid JSON and minimal separators (no space after colon or comma)
        parsed = json.loads(bytes1.decode("utf-8"))
        assert parsed["document_id"] == "clinsearch:pmid:12345678"
        assert b": " not in bytes1
        assert b", " not in bytes1

    def test_content_hash_changes_with_document_content(self) -> None:
        """Verify content hash changes if title or text changes."""
        doc1 = _make_sample_doc("clinsearch:pmid:12345678", title="Original Title")
        doc2 = _make_sample_doc("clinsearch:pmid:12345678", title="Modified Title")

        hash1 = compute_document_content_hash(doc1)
        hash2 = compute_document_content_hash(doc2)

        assert hash1 != hash2
        assert len(hash1) == 64


class TestNormalizeSourceRawHashes:
    """Tests for raw artifact hash normalization."""

    def test_normalization_deduplicates_and_sorts(self) -> None:
        """Verify normalization sorts and deduplicates hashes."""
        raw = ["hash_b", "hash_a", "  hash_b  ", "hash_c", ""]
        normalized = normalize_source_raw_hashes(raw)
        assert normalized == ("hash_a", "hash_b", "hash_c")

    def test_empty_or_none(self) -> None:
        """Verify None or empty sequences return empty tuple."""
        assert normalize_source_raw_hashes(None) == ()
        assert normalize_source_raw_hashes([]) == ()


class TestSnapshotDigestComputation:
    """Tests for byte-level snapshot digest computation."""

    def test_exact_byte_concatenation_format(self) -> None:
        """Verify exact byte concatenation: document_id=content_hash=raw_hashes\\n."""
        entry1 = ManifestDocumentEntry(
            document_id="clinsearch:pmid:1",
            relative_path="01/file1.json",
            content_hash="hash1",
            byte_size=100,
            source_raw_hashes=("raw1", "raw2"),
        )
        entry2 = ManifestDocumentEntry(
            document_id="clinsearch:pmid:2",
            relative_path="02/file2.json",
            content_hash="hash2",
            byte_size=200,
            source_raw_hashes=(),
        )

        digest = compute_snapshot_digest([entry2, entry1])  # Pass out of order

        # Expected sorted bytes:
        # clinsearch:pmid:1=hash1=raw1,raw2\n
        # clinsearch:pmid:2=hash2=\n
        expected_bytes = b"clinsearch:pmid:1=hash1=raw1,raw2\nclinsearch:pmid:2=hash2=\n"
        expected_digest = hashlib.sha256(expected_bytes).hexdigest()

        assert digest == expected_digest

    def test_snapshot_digest_changes_on_raw_hash_change(self) -> None:
        """Verify snapshot digest changes if source_raw_hashes change even if content is same."""
        entry1 = ManifestDocumentEntry(
            document_id="clinsearch:pmid:1",
            relative_path="01/file1.json",
            content_hash="hash1",
            byte_size=100,
            source_raw_hashes=("raw1",),
        )
        entry2 = ManifestDocumentEntry(
            document_id="clinsearch:pmid:1",
            relative_path="01/file1.json",
            content_hash="hash1",
            byte_size=100,
            source_raw_hashes=("raw2",),
        )

        digest1 = compute_snapshot_digest([entry1])
        digest2 = compute_snapshot_digest([entry2])

        assert digest1 != digest2

    def test_empty_entries_digest(self) -> None:
        """Verify empty entries produce SHA-256 of empty bytes."""
        digest = compute_snapshot_digest([])
        assert digest == hashlib.sha256(b"").hexdigest()
