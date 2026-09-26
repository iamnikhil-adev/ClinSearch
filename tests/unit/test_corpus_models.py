"""Unit tests for corpus domain and storage models."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from clinsearch.data.corpus.models import (
    BatchAddResult,
    CorpusManifest,
    CorpusVerificationResult,
    DocumentEnvelope,
    ManifestDocumentEntry,
    StoredDocumentMetadata,
)
from clinsearch.data.models import (
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)


def _make_sample_doc(doc_id: str = "clinsearch:pmid:12345678") -> BiomedicalDocument:
    return BiomedicalDocument(
        document_id=doc_id,
        identifiers=DocumentIdentifiers(pmid="12345678"),
        title="Sample Title",
        publication_date=PublicationDate(year=2024),
        provenance=Provenance(source="pubmed", schema_version="1.0.0"),
    )


class TestStoredDocumentMetadata:
    """Tests for StoredDocumentMetadata model."""

    def test_instantiation_and_defaults(self) -> None:
        now = datetime.now(UTC)
        meta = StoredDocumentMetadata(
            document_id="clinsearch:pmid:12345678",
            relative_path="a1/file.json",
            content_hash="abc",
            byte_size=1024,
            source_raw_hashes=("hash1",),
            stored_at=now,
            updated_at=now,
        )

        assert meta.document_id == "clinsearch:pmid:12345678"
        assert meta.source_raw_hashes == ("hash1",)
        assert meta.storage_schema_version == 1
        assert meta.document_schema_version == "1.0.0"

    def test_immutability(self) -> None:
        now = datetime.now(UTC)
        meta = StoredDocumentMetadata(
            document_id="clinsearch:pmid:12345678",
            relative_path="a1/file.json",
            content_hash="abc",
            byte_size=1024,
            stored_at=now,
            updated_at=now,
        )
        with pytest.raises(ValidationError):
            meta.document_id = "other"


class TestDocumentEnvelope:
    """Tests for DocumentEnvelope model."""

    def test_envelope_composition(self) -> None:
        now = datetime.now(UTC)
        doc = _make_sample_doc()
        meta = StoredDocumentMetadata(
            document_id=doc.document_id,
            relative_path="a1/file.json",
            content_hash="abc",
            byte_size=1024,
            stored_at=now,
            updated_at=now,
        )
        envelope = DocumentEnvelope(storage_metadata=meta, document=doc)

        assert envelope.storage_metadata.document_id == doc.document_id
        assert envelope.document.title == "Sample Title"

    def test_envelope_rejects_identity_mismatch(self) -> None:
        now = datetime.now(UTC)
        doc = _make_sample_doc(doc_id="clinsearch:pmid:1111")
        meta = StoredDocumentMetadata(
            document_id="clinsearch:pmid:9999",  # Mismatch
            relative_path="a1/file.json",
            content_hash="abc",
            byte_size=1024,
            stored_at=now,
            updated_at=now,
        )
        with pytest.raises(ValidationError, match="identity mismatch"):
            DocumentEnvelope(storage_metadata=meta, document=doc)


class TestCorpusManifest:
    """Tests for CorpusManifest model."""

    def test_manifest_validation(self) -> None:
        now = datetime.now(UTC)
        entry = ManifestDocumentEntry(
            document_id="clinsearch:pmid:12345678",
            relative_path="a1/file.json",
            content_hash="hash1",
            byte_size=500,
            source_raw_hashes=("raw1",),
            pmid="12345678",
        )
        manifest = CorpusManifest(
            snapshot_id="uuid-1234",
            snapshot_digest="digest-5678",
            created_at=now,
            total_documents=1,
            total_bytes=500,
            documents=(entry,),
        )

        assert manifest.snapshot_id == "uuid-1234"
        assert manifest.snapshot_digest == "digest-5678"
        assert len(manifest.documents) == 1
        assert manifest.documents[0].source_raw_hashes == ("raw1",)


class TestBatchAddResult:
    """Tests for BatchAddResult model and properties."""

    def test_batch_result_properties(self) -> None:
        result = BatchAddResult(
            added=(),
            duplicates=("doc1",),
            conflicts=("doc2",),
            failed=(("doc3", "I/O Error"),),
        )

        assert result.total_processed == 3
        assert result.has_errors is True

    def test_batch_result_success_has_no_errors(self) -> None:
        result = BatchAddResult(
            added=(),
            duplicates=("doc1",),
            conflicts=(),
            failed=(),
        )

        assert result.total_processed == 1
        assert result.has_errors is False


class TestCorpusVerificationResult:
    """Tests for CorpusVerificationResult."""

    def test_verification_result(self) -> None:
        res = CorpusVerificationResult(
            is_valid=False,
            missing_documents=("doc_a",),
            modified_documents=("doc_b",),
            digest_mismatch=True,
        )

        assert res.is_valid is False
        assert "doc_a" in res.missing_documents
        assert "doc_b" in res.modified_documents
        assert res.digest_mismatch is True
