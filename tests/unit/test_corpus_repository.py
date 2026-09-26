"""Unit tests for DocumentCorpus (storage atomicity, idempotency, indexes, snapshots)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from clinsearch.data.corpus import (
    DocumentCorpus,
    DocumentNotFoundError,
    DuplicateDocumentError,
)
from clinsearch.data.corpus.exceptions import CorpusIntegrityError
from clinsearch.data.models import (
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)

_FIXED_INGESTED_AT = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


def _make_doc(
    doc_id: str = "clinsearch:pmid:1001",
    pmid: str | None = "1001",
    doi: str | None = None,
    title: str = "Test Biomedical Document",
) -> BiomedicalDocument:
    return BiomedicalDocument(
        document_id=doc_id,
        identifiers=DocumentIdentifiers(pmid=pmid, doi=doi),
        title=title,
        publication_date=PublicationDate(year=2024),
        provenance=Provenance(
            source="pubmed",
            schema_version="1.0.0",
            ingested_at=_FIXED_INGESTED_AT,
        ),
    )


class TestSingleFileStorageAtomicity:
    """Tests for single-file envelope atomicity and simulated write failures."""

    def test_single_file_envelope_written(self, tmp_path: Path) -> None:
        """Verify storing a document creates exactly one .json file and no sidecars."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc()
        meta = corpus.add(doc, source_raw_hashes=["raw_hash_1"])

        envelope_file = tmp_path / Path(meta.relative_path)
        assert envelope_file.exists()

        # Confirm envelope structure in single file
        data = json.loads(envelope_file.read_text(encoding="utf-8"))
        assert "storage_metadata" in data
        assert "document" in data
        assert data["storage_metadata"]["document_id"] == doc.document_id
        assert data["document"]["title"] == doc.title

        # Confirm no sidecar .meta.json file exists
        meta_sidecar = envelope_file.with_suffix(".meta.json")
        assert not meta_sidecar.exists()

    def test_simulated_write_failure_cleans_temp_file(self, tmp_path: Path) -> None:
        """Verify write failure cleans up temporary files and leaves corpus intact."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc()

        with (
            patch("os.replace", side_effect=OSError("Simulated disk replacement failure")),
            pytest.raises(OSError, match="Simulated disk replacement failure"),
        ):
            corpus.add(doc)

        # Confirm no canonical file or orphaned temporary file was created
        assert len(corpus) == 0
        all_files = list(tmp_path.rglob("*"))
        # Only .manifests dir should exist
        assert not any(f.is_file() for f in all_files)


class TestIdempotentAddSemantics:
    """Tests for add() idempotency, duplicates, and integrity conflicts."""

    def test_duplicate_with_exist_ok_false_raises(self, tmp_path: Path) -> None:
        """Verify adding an existing ID with exist_ok=False raises DuplicateDocumentError."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc()
        corpus.add(doc, exist_ok=False)

        with pytest.raises(DuplicateDocumentError, match="already exists"):
            corpus.add(doc, exist_ok=False)

    def test_identical_document_with_exist_ok_true_succeeds(self, tmp_path: Path) -> None:
        """Verify adding an identical document with exist_ok=True succeeds idempotently."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc()
        meta1 = corpus.add(doc, exist_ok=False)
        meta2 = corpus.add(doc, exist_ok=True)

        assert meta1.content_hash == meta2.content_hash
        assert meta1.document_id == meta2.document_id
        assert len(corpus) == 1

    def test_conflicting_content_with_exist_ok_true_raises_integrity_error(
        self, tmp_path: Path
    ) -> None:
        """Verify adding conflicting content under existing ID raises CorpusIntegrityError."""
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc(title="Initial Title")
        corpus.add(doc1)

        doc2 = _make_doc(title="Conflicting Different Title")
        with pytest.raises(CorpusIntegrityError, match="Conflicting content"):
            corpus.add(doc2, exist_ok=True)


class TestUpdateAndProvenancePreservation:
    """Tests for update() and raw artifact hash preservation."""

    def test_update_preserves_raw_hashes_when_none(self, tmp_path: Path) -> None:
        """Verify update(source_raw_hashes=None) preserves existing raw hashes."""
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc()
        corpus.add(doc1, source_raw_hashes=["hash_original"])

        # Update document title without passing source_raw_hashes
        doc_updated = _make_doc(title="Updated Title")
        meta_updated = corpus.update(doc_updated, source_raw_hashes=None)

        assert meta_updated.source_raw_hashes == ("hash_original",)
        persisted = corpus.get(doc1.document_id)
        assert persisted.title == "Updated Title"

    def test_update_replaces_raw_hashes_when_provided(self, tmp_path: Path) -> None:
        """Verify update(source_raw_hashes=[...]) replaces existing raw hashes."""
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc()
        corpus.add(doc1, source_raw_hashes=["hash_original"])

        doc_updated = _make_doc(title="Updated Title 2")
        meta_updated = corpus.update(doc_updated, source_raw_hashes=["hash_new_1", "hash_new_2"])

        assert meta_updated.source_raw_hashes == ("hash_new_1", "hash_new_2")

    def test_update_non_existent_raises(self, tmp_path: Path) -> None:
        """Verify update on non-existent document raises DocumentNotFoundError."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc()
        with pytest.raises(DocumentNotFoundError):
            corpus.update(doc)


class TestSecondaryIndexLookups:
    """Tests for O(1) lookups by document_id, PMID, and DOI."""

    def test_lookup_by_pmid_with_m11_normalization(self, tmp_path: Path) -> None:
        """Verify get_by_pmid reuses M1.1 normalization (strips prefix and whitespace)."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc(doc_id="clinsearch:pmid:12345", pmid="12345")
        corpus.add(doc)

        assert corpus.get_by_pmid("12345") is not None
        assert corpus.get_by_pmid("PMID: 12345") is not None
        assert corpus.get_by_pmid("99999") is None
        assert corpus.get_by_pmid("invalid_pmid") is None

    def test_lookup_by_doi_with_m11_normalization(self, tmp_path: Path) -> None:
        """Verify get_by_doi reuses M1.1 normalization (case-insensitive and URL prefix)."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc(doc_id="clinsearch:doi:10.1000/182", doi="10.1000/182")
        corpus.add(doc)

        assert corpus.get_by_doi("10.1000/182") is not None
        assert corpus.get_by_doi("https://doi.org/10.1000/182") is not None
        assert corpus.get_by_doi("10.1000/nonexistent") is None

    def test_identifier_conflict_across_documents_raises(self, tmp_path: Path) -> None:
        """Verify adding another document with the same PMID raises CorpusIntegrityError."""
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc(doc_id="clinsearch:pmid:1001", pmid="1001")
        doc2 = _make_doc(doc_id="clinsearch:custom:2002", pmid="1001")

        corpus.add(doc1)
        with pytest.raises(CorpusIntegrityError, match="PMID conflict"):
            corpus.add(doc2)


class TestStartupIndexReconstruction:
    """Tests for reconstructing secondary indexes from existing disk envelopes."""

    def test_rebuild_indexes_from_single_envelope_files(self, tmp_path: Path) -> None:
        """Verify new DocumentCorpus instance rebuilds indexes without sidecars."""
        corpus1 = DocumentCorpus(tmp_path)
        doc1 = _make_doc(doc_id="clinsearch:pmid:1001", pmid="1001", doi="10.1000/1")
        doc2 = _make_doc(doc_id="clinsearch:pmid:1002", pmid="1002", doi="10.1000/2")
        corpus1.add(doc1)
        corpus1.add(doc2)

        # Re-initialize on same directory
        corpus2 = DocumentCorpus(tmp_path)
        assert len(corpus2) == 2
        assert corpus2.get_by_pmid("1001") is not None
        assert corpus2.get_by_doi("10.1000/2") is not None

    def test_corrupted_envelope_on_startup_raises_integrity_error(self, tmp_path: Path) -> None:
        """Verify corrupted envelope file aborts startup with CorpusIntegrityError."""
        corpus1 = DocumentCorpus(tmp_path)
        doc = _make_doc()
        meta = corpus1.add(doc)

        # Corrupt file
        envelope_path = tmp_path / Path(meta.relative_path)
        envelope_path.write_text("corrupted invalid json {{{", encoding="utf-8")

        with pytest.raises(CorpusIntegrityError, match="Corrupted or invalid"):
            DocumentCorpus(tmp_path)

    def test_tampered_content_detected_on_startup(self, tmp_path: Path) -> None:
        """Verify startup detects tampered document content with stale content_hash."""
        corpus1 = DocumentCorpus(tmp_path)
        doc = _make_doc()
        meta = corpus1.add(doc)

        envelope_path = tmp_path / Path(meta.relative_path)
        data = json.loads(envelope_path.read_text(encoding="utf-8"))
        # Tamper with document title without updating content_hash in metadata
        data["document"]["title"] = "Tampered Directly On Disk"
        envelope_path.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(CorpusIntegrityError, match="Content hash mismatch"):
            DocumentCorpus(tmp_path)

    def test_mismatched_relative_path_detected_on_startup(self, tmp_path: Path) -> None:
        """Verify startup detects stored relative_path mismatch against filesystem location."""
        corpus1 = DocumentCorpus(tmp_path)
        doc = _make_doc()
        meta = corpus1.add(doc)

        envelope_path = tmp_path / Path(meta.relative_path)
        data = json.loads(envelope_path.read_text(encoding="utf-8"))
        # Tamper stored relative_path
        data["storage_metadata"]["relative_path"] = "99/bogus_rel_path.json"
        envelope_path.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(CorpusIntegrityError, match="Stored relative_path mismatch"):
            DocumentCorpus(tmp_path)

    def test_mismatched_document_id_detected_on_startup(self, tmp_path: Path) -> None:
        """Verify startup detects envelope where metadata.document_id != document.document_id."""
        corpus1 = DocumentCorpus(tmp_path)
        doc = _make_doc(doc_id="clinsearch:pmid:1001")
        meta = corpus1.add(doc)

        envelope_path = tmp_path / Path(meta.relative_path)
        data = json.loads(envelope_path.read_text(encoding="utf-8"))
        # Tamper document.document_id
        data["document"]["document_id"] = "clinsearch:pmid:9999"
        envelope_path.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(CorpusIntegrityError):
            DocumentCorpus(tmp_path)


class TestBatchAddNonTransactional:
    """Tests for non-transactional add_batch() semantics."""

    def test_batch_add_records_outcomes_without_rollback(self, tmp_path: Path) -> None:
        """Verify add_batch processes all items and records added/duplicates/conflicts."""
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc(doc_id="clinsearch:pmid:1", pmid="1")
        corpus.add(doc1)

        # Batch: 1 identical duplicate, 1 conflict, 1 new
        doc1_dup = _make_doc(doc_id="clinsearch:pmid:1", pmid="1")
        doc1_conflict = _make_doc(doc_id="clinsearch:pmid:1", pmid="1", title="Conflicting")
        doc2 = _make_doc(doc_id="clinsearch:pmid:2", pmid="2")

        result = corpus.add_batch([doc1_dup, doc1_conflict, doc2], exist_ok=True)

        assert "clinsearch:pmid:1" in result.duplicates
        assert "clinsearch:pmid:1" in result.conflicts
        assert len(result.added) == 1
        assert result.added[0].document_id == "clinsearch:pmid:2"
        assert result.total_processed == 3
        assert result.has_errors is True


class TestSnapshotCreationAndVerification:
    """Tests for snapshot creation and 4-way verification."""

    def test_consecutive_snapshots_have_identical_digest(self, tmp_path: Path) -> None:
        """Verify consecutive snapshots of unchanged corpus have identical snapshot_digest."""
        corpus = DocumentCorpus(tmp_path)
        corpus.add(_make_doc(doc_id="clinsearch:pmid:1", pmid="1"))
        corpus.add(_make_doc(doc_id="clinsearch:pmid:2", pmid="2"))

        snap1 = corpus.create_snapshot()
        snap2 = corpus.create_snapshot()

        assert snap1.snapshot_id != snap2.snapshot_id
        assert snap1.created_at <= snap2.created_at
        assert snap1.snapshot_digest == snap2.snapshot_digest

    def test_verify_valid_snapshot(self, tmp_path: Path) -> None:
        """Verify snapshot verification passes for unchanged corpus."""
        corpus = DocumentCorpus(tmp_path)
        corpus.add(_make_doc())
        snapshot = corpus.create_snapshot()

        res = corpus.verify_snapshot(snapshot)
        assert res.is_valid is True

    def test_verify_detects_modified_document(self, tmp_path: Path) -> None:
        """Verify snapshot verification flags modified document content."""
        corpus = DocumentCorpus(tmp_path)
        doc = _make_doc()
        corpus.add(doc)
        snapshot = corpus.create_snapshot()

        # Update document
        corpus.update(_make_doc(title="Tampered Title"))

        res = corpus.verify_snapshot(snapshot)
        assert res.is_valid is False
        assert doc.document_id in res.modified_documents
        assert res.digest_mismatch is True

    def test_verify_detects_missing_and_extra_documents(self, tmp_path: Path) -> None:
        """Verify snapshot verification flags missing and extra documents."""
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc(doc_id="clinsearch:pmid:1", pmid="1")
        doc2 = _make_doc(doc_id="clinsearch:pmid:2", pmid="2")
        corpus.add(doc1)
        snapshot = corpus.create_snapshot()

        # Add doc2 (extra) and delete doc1 (missing)
        corpus.add(doc2)
        corpus.delete(doc1.document_id)

        res = corpus.verify_snapshot(snapshot)
        assert res.is_valid is False
        assert "clinsearch:pmid:1" in res.missing_documents
        assert "clinsearch:pmid:2" in res.extra_documents


class TestRawHashReverseAuditScanAndIteration:
    """Tests for O(N) audit scan and deterministic iteration."""

    def test_find_by_raw_hash(self, tmp_path: Path) -> None:
        """Verify find_by_raw_hash locates matching documents via audit scan."""
        corpus = DocumentCorpus(tmp_path)
        doc1 = _make_doc(doc_id="clinsearch:pmid:1", pmid="1")
        doc2 = _make_doc(doc_id="clinsearch:pmid:2", pmid="2")

        corpus.add(doc1, source_raw_hashes=["xml_hash_A"])
        corpus.add(doc2, source_raw_hashes=["xml_hash_B", "xml_hash_A"])

        found = corpus.find_by_raw_hash("xml_hash_A")
        assert len(found) == 2
        assert {d.document_id for d in found} == {"clinsearch:pmid:1", "clinsearch:pmid:2"}

        assert len(corpus.find_by_raw_hash("nonexistent_hash")) == 0

    def test_deterministic_iteration_and_stats(self, tmp_path: Path) -> None:
        """Verify iter_documents yields in lexicographical document_id order."""
        corpus = DocumentCorpus(tmp_path)
        corpus.add(_make_doc(doc_id="clinsearch:pmid:3", pmid="3"))
        corpus.add(_make_doc(doc_id="clinsearch:pmid:1", pmid="1"))
        corpus.add(_make_doc(doc_id="clinsearch:pmid:2", pmid="2"))

        ids = [doc.document_id for doc in corpus.iter_documents()]
        assert ids == ["clinsearch:pmid:1", "clinsearch:pmid:2", "clinsearch:pmid:3"]

        stats = corpus.stats()
        assert stats.total_documents == 3
        assert stats.pmid_count == 3
        assert stats.total_bytes > 0
