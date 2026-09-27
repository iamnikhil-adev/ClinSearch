"""Provider-independent persistent repository for canonical BiomedicalDocument instances.

Manages canonical document storage with single-file JSON envelope atomicity,
deterministic path sharding with Windows-safe collision resolution, secondary indexes
reusing M1.1 normalization, idempotent operations, and verifiable snapshots.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from clinsearch.data.corpus._path_utils import document_id_to_relative_path
from clinsearch.data.corpus._serialization import (
    compute_document_content_hash,
    compute_snapshot_digest,
    normalize_source_raw_hashes,
)
from clinsearch.data.corpus.exceptions import (
    CorpusIntegrityError,
    DocumentNotFoundError,
    DuplicateDocumentError,
)
from clinsearch.data.corpus.models import (
    BatchAddResult,
    CorpusManifest,
    CorpusStats,
    CorpusVerificationResult,
    DocumentEnvelope,
    ManifestDocumentEntry,
    StoredDocumentMetadata,
)
from clinsearch.data.models import BiomedicalDocument
from clinsearch.data.models.supporting import DocumentIdentifiers


class DocumentCorpus:
    """Persistent, provider-independent repository for canonical BiomedicalDocument records.

    Architecture:
    - Filesystem-based JSON document store with single-file JSON envelope atomicity.
    - Deterministic path sharding: `<corpus_dir>/<shard>/<stem>__<suffix>.json`.
    - Fast in-memory secondary indexes for O(1) lookup by document_id, PMID, and DOI.
    - Strictly non-transactional batch operations and O(N) linear audit scans.
    """

    def __init__(self, corpus_dir: Path | str) -> None:
        """Initialize DocumentCorpus and reconstruct secondary indexes from canonical envelopes.

        Parameters
        ----------
        corpus_dir : Path | str
            Base filesystem directory for the document corpus.

        Raises
        ------
        CorpusIntegrityError
            If conflicting identifiers or corrupted envelopes are encountered during startup.
        """
        self._corpus_dir = Path(corpus_dir).resolve()
        self._manifests_dir = self._corpus_dir / ".manifests"
        self._corpus_dir.mkdir(parents=True, exist_ok=True)
        self._manifests_dir.mkdir(parents=True, exist_ok=True)

        # In-memory indexes
        self._id_to_rel_path: dict[str, PurePosixPath] = {}
        self._id_to_meta: dict[str, StoredDocumentMetadata] = {}
        self._pmid_to_id: dict[str, str] = {}
        self._doi_to_id: dict[str, str] = {}

        self._rebuild_indexes_from_storage()

    @property
    def corpus_dir(self) -> Path:
        """Root filesystem path of the corpus directory."""
        return self._corpus_dir

    def __len__(self) -> int:
        """Return total number of documents in the corpus."""
        return len(self._id_to_meta)

    def __contains__(self, document_id: str) -> bool:
        """Check if a document_id is present in the corpus."""
        return document_id in self._id_to_meta

    def _rebuild_indexes_from_storage(self) -> None:
        """Scan canonical envelope files and reconstruct all secondary indexes."""
        # Scans only 2-character hex shard subdirectories (00..ff), ignoring .manifests
        for entry in self._corpus_dir.iterdir():
            if not entry.is_dir() or entry.name == ".manifests" or entry.name.startswith("."):
                continue

            for file_path in entry.iterdir():
                if not file_path.is_file():
                    continue
                filename = file_path.name
                if not filename.endswith(".json") or filename.startswith("."):
                    continue

                try:
                    envelope_data = json.loads(file_path.read_text(encoding="utf-8"))
                    envelope = DocumentEnvelope.model_validate(envelope_data)
                except Exception as e:
                    raise CorpusIntegrityError(
                        f"Corrupted or invalid document envelope at '{file_path}': {e}"
                    ) from e

                meta = envelope.storage_metadata
                doc = envelope.document
                doc_id = meta.document_id

                # 1. Identity consistency check
                if meta.document_id != doc.document_id:
                    raise CorpusIntegrityError(
                        f"Document ID mismatch at '{file_path}': "
                        f"storage_metadata.document_id '{meta.document_id}' != "
                        f"document.document_id '{doc.document_id}'."
                    )

                # 2. Recompute and validate canonical content hash
                recomputed_hash = compute_document_content_hash(doc)
                if meta.content_hash != recomputed_hash:
                    raise CorpusIntegrityError(
                        f"Content hash mismatch for document '{doc_id}' at '{file_path}': "
                        f"stored '{meta.content_hash}' != recomputed '{recomputed_hash}'."
                    )

                # 3. Relative path consistency:
                # storage_metadata.relative_path == actual filesystem relative path
                # == document_id_to_relative_path(doc_id)
                expected_rel_path = document_id_to_relative_path(doc.document_id)
                actual_rel_path = PurePosixPath(file_path.relative_to(self._corpus_dir).as_posix())
                stored_rel_path = PurePosixPath(meta.relative_path)

                if actual_rel_path != expected_rel_path:
                    raise CorpusIntegrityError(
                        f"Envelope filesystem path mismatch for document '{doc_id}': "
                        f"expected '{expected_rel_path}', found on disk at '{actual_rel_path}'."
                    )

                if stored_rel_path != actual_rel_path:
                    raise CorpusIntegrityError(
                        f"Stored relative_path mismatch for document '{doc_id}': "
                        f"stored '{stored_rel_path}' != disk path '{actual_rel_path}'."
                    )

                if doc_id in self._id_to_meta:
                    raise CorpusIntegrityError(f"Duplicate document_id '{doc_id}' found on disk.")

                self._id_to_rel_path[doc_id] = actual_rel_path
                self._id_to_meta[doc_id] = meta

                # Index PMID reusing M1.1 normalization
                if doc.identifiers.pmid:
                    norm_pmid = DocumentIdentifiers.normalize_pmid(doc.identifiers.pmid)
                    if norm_pmid:
                        if norm_pmid in self._pmid_to_id:
                            raise CorpusIntegrityError(
                                f"Duplicate PMID '{norm_pmid}' found across documents "
                                f"'{self._pmid_to_id[norm_pmid]}' and '{doc_id}'."
                            )
                        self._pmid_to_id[norm_pmid] = doc_id

                # Index DOI reusing M1.1 normalization
                if doc.identifiers.doi:
                    norm_doi = DocumentIdentifiers.normalize_doi(doc.identifiers.doi)
                    if norm_doi:
                        if norm_doi in self._doi_to_id:
                            raise CorpusIntegrityError(
                                f"Duplicate DOI '{norm_doi}' found across documents "
                                f"'{self._doi_to_id[norm_doi]}' and '{doc_id}'."
                            )
                        self._doi_to_id[norm_doi] = doc_id

    def _write_envelope_atomically(
        self, rel_path: PurePosixPath, envelope: DocumentEnvelope
    ) -> int:
        """Write DocumentEnvelope atomically to disk using a temporary file.

        Returns
        -------
        int
            Byte size of the written file.
        """
        target_path = self._corpus_dir / Path(rel_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        envelope_dict = envelope.model_dump(mode="json")
        envelope_json = json.dumps(
            envelope_dict,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        envelope_bytes = envelope_json.encode("utf-8")
        byte_size = len(envelope_bytes)

        # Write to temporary file in same directory for cross-filesystem atomic rename
        temp_fd, temp_path_str = tempfile.mkstemp(
            prefix=f"{target_path.name}.tmp.",
            dir=target_path.parent,
        )
        temp_path = Path(temp_path_str)
        try:
            with os.fdopen(temp_fd, "wb") as f:
                f.write(envelope_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, target_path)
        except Exception:
            if temp_path.exists():
                with contextlib.suppress(OSError):
                    temp_path.unlink()
            raise

        return byte_size

    def add(
        self,
        document: BiomedicalDocument,
        *,
        exist_ok: bool = False,
        source_raw_hashes: Sequence[str] | None = None,
    ) -> StoredDocumentMetadata:
        """Add a canonical BiomedicalDocument to the corpus atomically.

        Parameters
        ----------
        document : BiomedicalDocument
            The document to add.
        exist_ok : bool, default=False
            If True, identical documents succeed idempotently; conflicting documents raise.
        source_raw_hashes : Sequence[str] | None, default=None
            Optional sequence of source raw XML artifact SHA-256 hashes.

        Returns
        -------
        StoredDocumentMetadata
            Metadata for the stored document.

        Raises
        ------
        DuplicateDocumentError
            If document_id already exists and exist_ok=False.
        CorpusIntegrityError
            If document_id exists with conflicting content, or if an identifier collides.
        """
        doc_id = document.document_id
        content_hash = compute_document_content_hash(document)

        if doc_id in self._id_to_meta:
            existing_meta = self._id_to_meta[doc_id]
            if not exist_ok:
                raise DuplicateDocumentError(doc_id)
            if existing_meta.content_hash == content_hash:
                # Idempotent success
                return existing_meta
            raise CorpusIntegrityError(
                f"Conflicting content for document_id '{doc_id}': "
                f"existing hash {existing_meta.content_hash} != new hash {content_hash}."
            )

        # Validate secondary identifier uniqueness
        norm_pmid: str | None = None
        if document.identifiers.pmid:
            norm_pmid = DocumentIdentifiers.normalize_pmid(document.identifiers.pmid)
            if (
                norm_pmid
                and norm_pmid in self._pmid_to_id
                and self._pmid_to_id[norm_pmid] != doc_id
            ):
                raise CorpusIntegrityError(
                    f"PMID conflict: '{norm_pmid}' is already associated with document "
                    f"'{self._pmid_to_id[norm_pmid]}'."
                )

        norm_doi: str | None = None
        if document.identifiers.doi:
            norm_doi = DocumentIdentifiers.normalize_doi(document.identifiers.doi)
            if norm_doi and norm_doi in self._doi_to_id and self._doi_to_id[norm_doi] != doc_id:
                raise CorpusIntegrityError(
                    f"DOI conflict: '{norm_doi}' is already associated with document "
                    f"'{self._doi_to_id[norm_doi]}'."
                )

        now = datetime.now(UTC)
        rel_path = document_id_to_relative_path(doc_id)
        norm_raw_hashes = normalize_source_raw_hashes(source_raw_hashes)

        # Prepare metadata and envelope
        meta = StoredDocumentMetadata(
            document_id=doc_id,
            relative_path=str(rel_path),
            content_hash=content_hash,
            byte_size=0,  # Updated after writing
            source_raw_hashes=norm_raw_hashes,
            stored_at=now,
            updated_at=now,
            storage_schema_version=1,
            document_schema_version=document.provenance.schema_version,
        )
        envelope = DocumentEnvelope(storage_metadata=meta, document=document)

        written_bytes = self._write_envelope_atomically(rel_path, envelope)

        # Update metadata byte_size if needed
        if written_bytes != meta.byte_size:
            meta = StoredDocumentMetadata(
                document_id=meta.document_id,
                relative_path=meta.relative_path,
                content_hash=meta.content_hash,
                byte_size=written_bytes,
                source_raw_hashes=meta.source_raw_hashes,
                stored_at=meta.stored_at,
                updated_at=meta.updated_at,
                storage_schema_version=meta.storage_schema_version,
                document_schema_version=meta.document_schema_version,
            )

        # Update in-memory indexes
        self._id_to_rel_path[doc_id] = rel_path
        self._id_to_meta[doc_id] = meta
        if norm_pmid:
            self._pmid_to_id[norm_pmid] = doc_id
        if norm_doi:
            self._doi_to_id[norm_doi] = doc_id

        return meta

    def update(
        self,
        document: BiomedicalDocument,
        *,
        source_raw_hashes: Sequence[str] | None = None,
    ) -> StoredDocumentMetadata:
        """Update an existing canonical document in the corpus.

        Parameters
        ----------
        document : BiomedicalDocument
            The document with updated content.
        source_raw_hashes : Sequence[str] | None, default=None
            If None, preserves existing source_raw_hashes. If a sequence, replaces them.

        Returns
        -------
        StoredDocumentMetadata
            Updated storage metadata.

        Raises
        ------
        DocumentNotFoundError
            If document.document_id is not in the corpus.
        CorpusIntegrityError
            If updated identifiers conflict with another document.
        """
        doc_id = document.document_id
        if doc_id not in self._id_to_meta:
            raise DocumentNotFoundError(doc_id)

        existing_meta = self._id_to_meta[doc_id]

        # Preserve or replace source raw hashes
        if source_raw_hashes is None:
            raw_hashes = existing_meta.source_raw_hashes
        else:
            raw_hashes = normalize_source_raw_hashes(source_raw_hashes)

        # Validate secondary identifiers against OTHER documents
        norm_pmid: str | None = None
        if document.identifiers.pmid:
            norm_pmid = DocumentIdentifiers.normalize_pmid(document.identifiers.pmid)
            if (
                norm_pmid
                and norm_pmid in self._pmid_to_id
                and self._pmid_to_id[norm_pmid] != doc_id
            ):
                raise CorpusIntegrityError(
                    f"PMID conflict: '{norm_pmid}' is already claimed by document "
                    f"'{self._pmid_to_id[norm_pmid]}'."
                )

        norm_doi: str | None = None
        if document.identifiers.doi:
            norm_doi = DocumentIdentifiers.normalize_doi(document.identifiers.doi)
            if norm_doi and norm_doi in self._doi_to_id and self._doi_to_id[norm_doi] != doc_id:
                raise CorpusIntegrityError(
                    f"DOI conflict: '{norm_doi}' is already claimed by document "
                    f"'{self._doi_to_id[norm_doi]}'."
                )

        content_hash = compute_document_content_hash(document)
        rel_path = self._id_to_rel_path[doc_id]
        now = datetime.now(UTC)

        meta = StoredDocumentMetadata(
            document_id=doc_id,
            relative_path=str(rel_path),
            content_hash=content_hash,
            byte_size=0,
            source_raw_hashes=raw_hashes,
            stored_at=existing_meta.stored_at,
            updated_at=now,
            storage_schema_version=1,
            document_schema_version=document.provenance.schema_version,
        )
        envelope = DocumentEnvelope(storage_metadata=meta, document=document)
        written_bytes = self._write_envelope_atomically(rel_path, envelope)

        if written_bytes != meta.byte_size:
            meta = StoredDocumentMetadata(
                document_id=meta.document_id,
                relative_path=meta.relative_path,
                content_hash=meta.content_hash,
                byte_size=written_bytes,
                source_raw_hashes=meta.source_raw_hashes,
                stored_at=meta.stored_at,
                updated_at=meta.updated_at,
                storage_schema_version=meta.storage_schema_version,
                document_schema_version=meta.document_schema_version,
            )

        # Clean old index entries if changed
        for p, id_ in list(self._pmid_to_id.items()):
            if id_ == doc_id and p != norm_pmid:
                del self._pmid_to_id[p]
        for d, id_ in list(self._doi_to_id.items()):
            if id_ == doc_id and d != norm_doi:
                del self._doi_to_id[d]

        self._id_to_meta[doc_id] = meta
        if norm_pmid:
            self._pmid_to_id[norm_pmid] = doc_id
        if norm_doi:
            self._doi_to_id[norm_doi] = doc_id

        return meta

    def add_batch(
        self,
        documents: Iterable[BiomedicalDocument],
        *,
        exist_ok: bool = False,
    ) -> BatchAddResult:
        """Add multiple documents non-transactionally, capturing item outcomes without rollback.

        Parameters
        ----------
        documents : Iterable[BiomedicalDocument]
            Documents to store.
        exist_ok : bool, default=False
            If True, identical documents succeed idempotently.

        Returns
        -------
        BatchAddResult
            Detailed outcomes: added, duplicates, conflicts, and unexpected failures.
        """
        added: list[StoredDocumentMetadata] = []
        duplicates: list[str] = []
        conflicts: list[str] = []
        failed: list[tuple[str, str]] = []

        for doc in documents:
            doc_id = doc.document_id
            try:
                if doc_id in self._id_to_meta:
                    if not exist_ok:
                        conflicts.append(doc_id)
                        continue
                    # Check identical vs conflicting
                    content_hash = compute_document_content_hash(doc)
                    if self._id_to_meta[doc_id].content_hash == content_hash:
                        duplicates.append(doc_id)
                        continue
                    conflicts.append(doc_id)
                    continue

                meta = self.add(doc, exist_ok=False)
                added.append(meta)
            except DuplicateDocumentError, CorpusIntegrityError:
                conflicts.append(doc_id)
            except Exception as e:
                failed.append((doc_id, str(e)))

        return BatchAddResult(
            added=tuple(added),
            duplicates=tuple(duplicates),
            conflicts=tuple(conflicts),
            failed=tuple(failed),
        )

    def get(self, document_id: str) -> BiomedicalDocument:
        """Retrieve a canonical document by document_id in O(1) time.

        Parameters
        ----------
        document_id : str
            Canonical document identifier.

        Returns
        -------
        BiomedicalDocument
            The stored domain document.

        Raises
        ------
        DocumentNotFoundError
            If document_id does not exist in the corpus.
        """
        if document_id not in self._id_to_rel_path:
            raise DocumentNotFoundError(document_id)

        file_path = self._corpus_dir / Path(self._id_to_rel_path[document_id])
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
            envelope = DocumentEnvelope.model_validate(data)
            return envelope.document
        except Exception as e:
            raise CorpusIntegrityError(
                f"Failed to read document envelope at '{file_path}': {e}"
            ) from e

    def get_by_pmid(self, pmid: str) -> BiomedicalDocument | None:
        """Retrieve a document by PMID in O(1) time reusing M1.1 normalization.

        Parameters
        ----------
        pmid : str
            Raw or normalized PubMed identifier.

        Returns
        -------
        BiomedicalDocument | None
            Matching document, or None if not found or invalid format.
        """
        try:
            norm_pmid = DocumentIdentifiers.normalize_pmid(pmid)
        except ValueError:
            return None
        if not norm_pmid or norm_pmid not in self._pmid_to_id:
            return None
        return self.get(self._pmid_to_id[norm_pmid])

    def get_by_doi(self, doi: str) -> BiomedicalDocument | None:
        """Retrieve a document by DOI in O(1) time reusing M1.1 normalization.

        Parameters
        ----------
        doi : str
            Raw or URL-formatted Digital Object Identifier.

        Returns
        -------
        BiomedicalDocument | None
            Matching document, or None if not found or invalid format.
        """
        try:
            norm_doi = DocumentIdentifiers.normalize_doi(doi)
        except ValueError:
            return None
        if not norm_doi or norm_doi not in self._doi_to_id:
            return None
        return self.get(self._doi_to_id[norm_doi])

    def delete(self, document_id: str) -> bool:
        """Delete a document and update secondary indexes.

        Parameters
        ----------
        document_id : str
            Canonical document identifier to remove.

        Returns
        -------
        bool
            True if document was deleted, False if document was not found.
        """
        if document_id not in self._id_to_rel_path:
            return False

        rel_path = self._id_to_rel_path[document_id]
        file_path = self._corpus_dir / Path(rel_path)

        if file_path.exists():
            file_path.unlink()

        # Clean indexes
        del self._id_to_rel_path[document_id]
        del self._id_to_meta[document_id]
        for p, id_ in list(self._pmid_to_id.items()):
            if id_ == document_id:
                del self._pmid_to_id[p]
        for d, id_ in list(self._doi_to_id.items()):
            if id_ == document_id:
                del self._doi_to_id[d]

        return True

    def iter_documents(self) -> Iterator[BiomedicalDocument]:
        """Yield all documents in deterministic lexicographical document_id order."""
        for doc_id in sorted(self._id_to_meta.keys()):
            yield self.get(doc_id)

    def find_by_raw_hash(self, raw_hash: str) -> list[BiomedicalDocument]:
        """Scan-based O(N) audit search identifying documents derived from a raw XML artifact hash.

        Parameters
        ----------
        raw_hash : str
            SHA-256 hash of a raw XML artifact.

        Returns
        -------
        list[BiomedicalDocument]
            List of documents having raw_hash in their source_raw_hashes.
        """
        target = raw_hash.strip()
        matching_ids = [
            doc_id for doc_id, meta in self._id_to_meta.items() if target in meta.source_raw_hashes
        ]
        return [self.get(doc_id) for doc_id in sorted(matching_ids)]

    def create_snapshot(self, snapshot_id: str | None = None) -> CorpusManifest:
        """Generate a reproducible snapshot manifest verifying active corpus state.

        The manifest distinguishes execution identity (snapshot_id, created_at) from
        corpus state (snapshot_digest). Uses strictly relative paths.

        Parameters
        ----------
        snapshot_id : str | None, default=None
            Optional explicit snapshot identifier. If None, a new random UUID is generated.

        Returns
        -------
        CorpusManifest
            The generated and saved snapshot manifest.
        """
        sid = snapshot_id.strip() if snapshot_id and snapshot_id.strip() else str(uuid.uuid4())
        created_at = datetime.now(UTC)

        entries: list[ManifestDocumentEntry] = []
        total_bytes = 0

        for doc_id in sorted(self._id_to_meta.keys()):
            meta = self._id_to_meta[doc_id]
            doc = self.get(doc_id)
            total_bytes += meta.byte_size

            entry = ManifestDocumentEntry(
                document_id=doc_id,
                relative_path=str(meta.relative_path),
                content_hash=meta.content_hash,
                byte_size=meta.byte_size,
                source_raw_hashes=meta.source_raw_hashes,
                pmid=doc.identifiers.pmid,
                doi=doc.identifiers.doi,
            )
            entries.append(entry)

        snapshot_digest = compute_snapshot_digest(entries)

        manifest = CorpusManifest(
            snapshot_id=sid,
            snapshot_digest=snapshot_digest,
            created_at=created_at,
            total_documents=len(entries),
            total_bytes=total_bytes,
            documents=tuple(entries),
        )

        manifest_file = self._manifests_dir / f"manifest_{sid}.json"
        manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        return manifest

    def get_snapshot(self, snapshot_id: str) -> CorpusManifest:
        """Load and parse a saved snapshot manifest by identifier.

        Parameters
        ----------
        snapshot_id : str
            Identifier of the snapshot to load.

        Returns
        -------
        CorpusManifest
            Parsed snapshot manifest.

        Raises
        ------
        DocumentNotFoundError
            If manifest file for snapshot_id does not exist.
        CorpusIntegrityError
            If manifest file is corrupt or unparseable.
        """
        manifest_file = self._manifests_dir / f"manifest_{snapshot_id}.json"
        if not manifest_file.is_file():
            raise DocumentNotFoundError(f"Snapshot manifest '{snapshot_id}' not found.")

        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            return CorpusManifest.model_validate(data)
        except Exception as exc:
            raise CorpusIntegrityError(f"Corrupt snapshot manifest '{snapshot_id}': {exc}") from exc

    def verify_snapshot(self, manifest: CorpusManifest) -> CorpusVerificationResult:
        """Verify the active corpus state against a snapshot manifest.

        Detects missing, extra, modified, and path-relocated documents, and checks snapshot_digest.

        Parameters
        ----------
        manifest : CorpusManifest
            The manifest to verify against.

        Returns
        -------
        CorpusVerificationResult
            Detailed diagnostic verification findings.
        """
        manifest_entries = {entry.document_id: entry for entry in manifest.documents}
        active_ids = set(self._id_to_meta.keys())
        manifest_ids = set(manifest_entries.keys())

        missing = sorted(manifest_ids - active_ids)
        extra = sorted(active_ids - manifest_ids)

        modified: list[str] = []
        changed_paths: list[str] = []

        common_ids = manifest_ids & active_ids
        for doc_id in sorted(common_ids):
            entry = manifest_entries[doc_id]
            current_meta = self._id_to_meta[doc_id]

            if current_meta.relative_path != entry.relative_path:
                changed_paths.append(doc_id)

            if current_meta.content_hash != entry.content_hash:
                modified.append(doc_id)

        # Compute active snapshot digest using current state
        active_entries: list[ManifestDocumentEntry] = []
        for doc_id in sorted(active_ids):
            meta = self._id_to_meta[doc_id]
            doc = self.get(doc_id)
            active_entries.append(
                ManifestDocumentEntry(
                    document_id=doc_id,
                    relative_path=str(meta.relative_path),
                    content_hash=meta.content_hash,
                    byte_size=meta.byte_size,
                    source_raw_hashes=meta.source_raw_hashes,
                    pmid=doc.identifiers.pmid,
                    doi=doc.identifiers.doi,
                )
            )

        active_digest = compute_snapshot_digest(active_entries)
        digest_mismatch = active_digest != manifest.snapshot_digest

        is_valid = not (missing or extra or modified or changed_paths or digest_mismatch)

        return CorpusVerificationResult(
            is_valid=is_valid,
            missing_documents=tuple(missing),
            extra_documents=tuple(extra),
            modified_documents=tuple(modified),
            changed_paths=tuple(changed_paths),
            digest_mismatch=digest_mismatch,
        )

    def stats(self) -> CorpusStats:
        """Return diagnostic statistics for the corpus."""
        return CorpusStats(
            total_documents=len(self),
            total_bytes=sum(m.byte_size for m in self._id_to_meta.values()),
            pmid_count=len(self._pmid_to_id),
            doi_count=len(self._doi_to_id),
        )
