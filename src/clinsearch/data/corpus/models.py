"""Storage-level metadata, envelopes, and diagnostic models for the document corpus."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field, field_validator, model_validator

from clinsearch.data.models import BiomedicalDocument
from clinsearch.data.models.supporting import BaseDomainModel


class StoredDocumentMetadata(BaseDomainModel):
    """Metadata tracking file identity, content hash, and raw artifact linkage."""

    document_id: str = Field(
        description="Authoritative document identity matching the document payload."
    )
    relative_path: str = Field(
        description="Relative filesystem path from corpus root to the envelope file."
    )
    content_hash: str = Field(
        description="Deterministic SHA-256 hex digest of canonical document UTF-8 bytes."
    )
    byte_size: int = Field(ge=0, description="On-disk size of the document envelope in bytes.")
    source_raw_hashes: tuple[str, ...] = Field(
        default=(),
        description="Deterministic sorted tuple of SHA-256 hashes of source raw XML artifacts.",
    )
    stored_at: datetime = Field(description="UTC timestamp when document was first stored.")
    updated_at: datetime = Field(description="UTC timestamp when document was last modified.")
    storage_schema_version: int = Field(
        default=1,
        description="Integer version tracking storage layout and envelope format evolution.",
    )
    document_schema_version: str = Field(
        default="1.0.0",
        description="Canonical BiomedicalDocument domain model schema version.",
    )

    @field_validator("source_raw_hashes", mode="before")
    @classmethod
    def coerce_source_raw_hashes(cls, v: Any) -> tuple[str, ...]:
        """Ensure source_raw_hashes is an immutable tuple of strings."""
        if v is None:
            return ()
        if isinstance(v, (list, tuple, set)):
            return tuple(str(x) for x in v)
        return (str(v),)


class DocumentEnvelope(BaseDomainModel):
    """Single-file envelope containing metadata and canonical document payload.

    Provides storage atomicity: one document = one file = one atomic write.
    """

    storage_metadata: StoredDocumentMetadata = Field(
        description="Authoritative storage and provenance metadata."
    )
    document: BiomedicalDocument = Field(description="Full canonical domain document entity.")

    @model_validator(mode="after")
    def validate_document_id_consistency(self) -> DocumentEnvelope:
        """Enforce identity invariant: storage_metadata.document_id == document.document_id."""
        if self.storage_metadata.document_id != self.document.document_id:
            raise ValueError(
                f"DocumentEnvelope identity mismatch: "
                f"storage_metadata.document_id '{self.storage_metadata.document_id}' != "
                f"document.document_id '{self.document.document_id}'."
            )
        return self


class ManifestDocumentEntry(BaseDomainModel):
    """Document entry in a corpus snapshot manifest with relative path and raw hashes."""

    document_id: str = Field(description="Canonical document identifier.")
    relative_path: str = Field(description="Strictly relative path within the corpus directory.")
    content_hash: str = Field(description="SHA-256 digest of canonical document UTF-8 bytes.")
    byte_size: int = Field(ge=0, description="Envelope byte size on disk.")
    source_raw_hashes: tuple[str, ...] = Field(
        default=(),
        description="Deterministic sorted tuple of source raw XML artifact hashes.",
    )
    pmid: str | None = Field(default=None, description="Normalized positive decimal PMID.")
    doi: str | None = Field(default=None, description="Normalized Digital Object Identifier.")

    @field_validator("source_raw_hashes", mode="before")
    @classmethod
    def coerce_source_raw_hashes(cls, v: Any) -> tuple[str, ...]:
        if v is None:
            return ()
        if isinstance(v, (list, tuple, set)):
            return tuple(str(x) for x in v)
        return (str(v),)


class CorpusManifest(BaseDomainModel):
    """Reproducible snapshot manifest verifying corpus state."""

    snapshot_id: str = Field(description="UUID4 string identifying this snapshot execution run.")
    snapshot_digest: str = Field(
        description="Deterministic SHA-256 digest of entire corpus content state."
    )
    created_at: datetime = Field(description="UTC timestamp of snapshot creation.")
    total_documents: int = Field(ge=0, description="Total number of documents in the snapshot.")
    total_bytes: int = Field(ge=0, description="Total byte size of all document envelopes.")
    documents: tuple[ManifestDocumentEntry, ...] = Field(
        default=(),
        description="Lexicographically sorted tuple of document entries by document_id.",
    )

    @field_validator("documents", mode="before")
    @classmethod
    def coerce_documents(cls, v: Any) -> tuple[ManifestDocumentEntry, ...]:
        if v is None:
            return ()
        if isinstance(v, (list, tuple, set)):
            return tuple(v)
        return (v,)


class CorpusVerificationResult(BaseDomainModel):
    """Detailed diagnostic result of verifying a corpus against a snapshot manifest."""

    is_valid: bool = Field(description="True if active corpus exactly matches manifest.")
    missing_documents: tuple[str, ...] = Field(
        default=(),
        description="Document IDs present in manifest but missing from active corpus.",
    )
    extra_documents: tuple[str, ...] = Field(
        default=(),
        description="Document IDs present in active corpus but absent from manifest.",
    )
    modified_documents: tuple[str, ...] = Field(
        default=(),
        description="Document IDs where active content_hash differs from manifest.",
    )
    changed_paths: tuple[str, ...] = Field(
        default=(),
        description="Document IDs where relative path on disk differs from manifest.",
    )
    digest_mismatch: bool = Field(
        default=False,
        description="True if the active snapshot_digest differs from manifest.snapshot_digest.",
    )


class BatchAddResult(BaseDomainModel):
    """Summary of a non-transactional batch add operation."""

    added: tuple[StoredDocumentMetadata, ...] = Field(
        default=(),
        description="Metadata for documents successfully added.",
    )
    duplicates: tuple[str, ...] = Field(
        default=(),
        description="Document IDs of identical documents skipped under exist_ok=True.",
    )
    conflicts: tuple[str, ...] = Field(
        default=(),
        description="Document IDs with conflicting content or duplicate ID violations.",
    )
    failed: tuple[tuple[str, str], ...] = Field(
        default=(),
        description=(
            "Tuple of (document_id, error_message) for unexpected I/O or serialization failures."
        ),
    )

    @property
    def total_processed(self) -> int:
        """Total number of documents processed in the batch."""
        return len(self.added) + len(self.duplicates) + len(self.conflicts) + len(self.failed)

    @property
    def has_errors(self) -> bool:
        """Return True if any conflicts or failures occurred."""
        return bool(self.conflicts or self.failed)


class CorpusStats(BaseDomainModel):
    """Diagnostic statistics for a DocumentCorpus."""

    total_documents: int = Field(ge=0, description="Total number of stored documents.")
    total_bytes: int = Field(ge=0, description="Total byte size of all stored document envelopes.")
    pmid_count: int = Field(ge=0, description="Total documents with indexed PMID.")
    doi_count: int = Field(ge=0, description="Total documents with indexed DOI.")
