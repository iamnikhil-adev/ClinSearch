"""Atomic disk persistence for hybrid indexes.

Implements the atomic write protocol:
    1. Write artifacts to a temporary staging directory.
    2. Compute SHA-256 checksums of all artifact files.
    3. Write manifest.json with checksums.
    4. Atomically move staging directory to target location.

Load-time validation verifies manifest schema, artifact checksums,
dimension alignment, chunk ID mapping integrity, and provenance fields.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import faiss

from clinsearch.data.chunking.models import DocumentChunk
from clinsearch.data.indexing.dense import FaissDenseIndex
from clinsearch.data.indexing.exceptions import (
    IndexAlreadyExistsError,
    IndexIntegrityError,
    IndexNotFoundError,
)
from clinsearch.data.indexing.lexical import BM25LexicalIndex
from clinsearch.data.indexing.models import IndexManifest
from clinsearch.data.indexing.tokenizer import BiomedicalTokenizer

if TYPE_CHECKING:
    from clinsearch.retrieval.persistent_resolver import PersistentChunkResolver


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class IndexRepository:
    """Atomic disk persistence, checksum validation, and manifest verification.

    Persistence layout::

        <base_path>/
            <index_id>/
                manifest.json
                dense.faiss
                chunk_ids.json
                lexical.json
                chunks.jsonl
    """

    def __init__(self, base_path: Path) -> None:
        self._base_path = base_path

    @property
    def base_path(self) -> Path:
        """Root directory for all index artifacts."""
        return self._base_path

    def save(
        self,
        dense_index: FaissDenseIndex,
        lexical_index: BM25LexicalIndex,
        manifest: IndexManifest,
        overwrite: bool = False,
        chunks: Sequence[DocumentChunk] | None = None,
    ) -> Path:
        """Atomically persist index artifacts to disk.

        Args:
            dense_index: Built FAISS dense index.
            lexical_index: Built BM25 lexical index.
            manifest: Index provenance manifest (checksums will be computed).
            overwrite: If True, replace existing index. Default False.

        Returns:
            Path to the persisted index directory.

        Raises:
            IndexAlreadyExistsError: If index exists and ``overwrite=False``.
        """
        target_dir = self._base_path / manifest.index_id

        if target_dir.exists() and not overwrite:
            raise IndexAlreadyExistsError(
                f"Index '{manifest.index_id}' already exists at {target_dir}. "
                "Set overwrite=True to replace."
            )

        # Create base path if needed
        self._base_path.mkdir(parents=True, exist_ok=True)

        # Create staging directory
        staging_id = uuid.uuid4().hex[:8]
        staging_dir = self._base_path / f".tmp_idx_{staging_id}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Write FAISS index
            dense_path = staging_dir / "dense.faiss"
            faiss.write_index(dense_index.faiss_index, str(dense_path))

            # Write chunk ID mapping
            chunk_ids_path = staging_dir / "chunk_ids.json"
            chunk_ids_data = json.dumps(
                list(dense_index.chunk_ids),
                indent=None,
                separators=(",", ":"),
            )
            chunk_ids_path.write_text(chunk_ids_data, encoding="utf-8")

            # Write lexical index
            lexical_path = staging_dir / "lexical.json"
            lexical_data = self._serialize_lexical(lexical_index)
            lexical_path.write_text(
                json.dumps(lexical_data, indent=None, separators=(",", ":")),
                encoding="utf-8",
            )

            # Compute SHA-256 checksums
            checksums = {
                "dense.faiss": _sha256_file(dense_path),
                "chunk_ids.json": _sha256_file(chunk_ids_path),
                "lexical.json": _sha256_file(lexical_path),
            }

            # Write chunks.jsonl if chunks provided
            if chunks is not None:
                if len(chunks) != len(dense_index.chunk_ids):
                    raise ValueError(
                        f"Chunk count ({len(chunks)}) does not match "
                        f"dense_index chunk_ids count ({len(dense_index.chunk_ids)})."
                    )
                chunk_id_tuple = tuple(c.chunk_id for c in chunks)
                if chunk_id_tuple != dense_index.chunk_ids:
                    raise ValueError(
                        "Chunks sequence chunk_ids do not match dense_index.chunk_ids order."
                    )
                chunks_path = staging_dir / "chunks.jsonl"
                lines = [c.model_dump_json() for c in chunks]
                chunks_path.write_text(
                    "\n".join(lines) + ("\n" if lines else ""),
                    encoding="utf-8",
                )
                checksums["chunks.jsonl"] = _sha256_file(chunks_path)

            # Write manifest with computed checksums
            manifest_with_checksums = manifest.model_copy(update={"artifact_checksums": checksums})
            manifest_path = staging_dir / "manifest.json"
            manifest_path.write_text(
                manifest_with_checksums.model_dump_json(indent=2),
                encoding="utf-8",
            )

            # Safe replacement protocol if overwriting
            backup_dir: Path | None = None
            if target_dir.exists():
                backup_id = uuid.uuid4().hex[:8]
                backup_dir = self._base_path / f".backup_idx_{backup_id}"
                shutil.move(str(target_dir), str(backup_dir))

            try:
                # Move staging to target
                shutil.move(str(staging_dir), str(target_dir))
                if backup_dir and backup_dir.exists():
                    shutil.rmtree(backup_dir)
            except Exception:
                # Restore backup on failure if target replacement failed
                if backup_dir and backup_dir.exists():
                    if target_dir.exists():
                        shutil.rmtree(target_dir)
                    shutil.move(str(backup_dir), str(target_dir))
                raise

            return target_dir

        except Exception:
            # Clean up staging directory on failure
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            raise

    def load(self, index_id: str) -> tuple[FaissDenseIndex, BM25LexicalIndex, IndexManifest]:
        """Load and validate index artifacts from disk.

        Performs comprehensive validation:
            - Manifest schema and version.
            - Artifact file SHA-256 checksums.
            - FAISS index dimension vs manifest.
            - Chunk ID mapping length vs FAISS ntotal.
            - Chunk ID uniqueness.
            - Provenance field presence.

        Args:
            index_id: 16-character deterministic index identity.

        Returns:
            Tuple of (FaissDenseIndex, BM25LexicalIndex, IndexManifest).

        Raises:
            IndexNotFoundError: If index_id directory does not exist.
            IndexIntegrityError: On any validation failure.
        """
        index_dir = self._base_path / index_id

        if not index_dir.exists():
            raise IndexNotFoundError(f"Index '{index_id}' not found at {index_dir}.")

        # 1. Read and validate manifest
        manifest_path = index_dir / "manifest.json"
        if not manifest_path.exists():
            raise IndexIntegrityError(f"Missing manifest.json in {index_dir}.")

        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = IndexManifest.model_validate(manifest_data)
        except IndexIntegrityError:
            raise
        except Exception as e:
            raise IndexIntegrityError(f"Invalid manifest.json: {e}") from e

        # 2. Validate provenance fields
        self._validate_manifest_fields(manifest)

        # 3. Validate artifact checksums
        for filename, expected_hash in manifest.artifact_checksums.items():
            file_path = index_dir / filename
            if not file_path.exists():
                raise IndexIntegrityError(f"Missing artifact file: {filename}")
            actual_hash = _sha256_file(file_path)
            if actual_hash != expected_hash:
                raise IndexIntegrityError(
                    f"Checksum mismatch for {filename}: "
                    f"expected {expected_hash}, got {actual_hash}."
                )

        # 4. Load FAISS index
        dense_path = index_dir / "dense.faiss"
        faiss_index = faiss.read_index(str(dense_path))

        # Validate FAISS dimension
        if int(faiss_index.d) != manifest.embedding_dimension:
            raise IndexIntegrityError(
                f"FAISS index dimension ({faiss_index.d}) does not match "
                f"manifest embedding_dimension ({manifest.embedding_dimension})."
            )

        # 5. Load chunk ID mapping
        chunk_ids_path = index_dir / "chunk_ids.json"
        chunk_ids_data = json.loads(chunk_ids_path.read_text(encoding="utf-8"))
        chunk_ids = tuple(str(x) for x in chunk_ids_data)

        # Validate chunk ID mapping length
        if len(chunk_ids) != int(faiss_index.ntotal):
            raise IndexIntegrityError(
                f"Chunk ID count ({len(chunk_ids)}) does not match "
                f"FAISS ntotal ({faiss_index.ntotal})."
            )

        # Validate chunk ID uniqueness
        if len(set(chunk_ids)) != len(chunk_ids):
            raise IndexIntegrityError("Duplicate chunk IDs detected in loaded mapping.")

        # Build dense index
        dense_index = FaissDenseIndex(
            faiss_index=faiss_index,
            chunk_ids=chunk_ids,
            embedding_fingerprint=manifest.embedding_fingerprint,
            dimension=manifest.embedding_dimension,
        )

        # 5b. Validate chunks.jsonl alignment if present in manifest
        if "chunks.jsonl" in manifest.artifact_checksums:
            chunks_path = index_dir / "chunks.jsonl"
            if not chunks_path.is_file():
                raise IndexIntegrityError("Missing artifact file: chunks.jsonl")

            loaded_chunk_ids: list[str] = []
            seen_ids: set[str] = set()
            with open(chunks_path, encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        chunk_obj = json.loads(raw)
                        cid = str(chunk_obj["chunk_id"])
                    except Exception as exc:
                        raise IndexIntegrityError(
                            f"Corrupt chunk record at line {line_no} in chunks.jsonl: {exc}"
                        ) from exc
                    if cid in seen_ids:
                        raise IndexIntegrityError(
                            f"Duplicate chunk_id '{cid}' detected in chunks.jsonl "
                            f"at line {line_no}."
                        )
                    seen_ids.add(cid)
                    loaded_chunk_ids.append(cid)

            if len(loaded_chunk_ids) != len(chunk_ids):
                raise IndexIntegrityError(
                    f"Chunk ID count mismatch between chunks.jsonl ({len(loaded_chunk_ids)}) "
                    f"and chunk_ids.json ({len(chunk_ids)})."
                )
            if tuple(loaded_chunk_ids) != chunk_ids:
                raise IndexIntegrityError(
                    "Chunk ID ordering mismatch between chunks.jsonl and chunk_ids.json."
                )

        # 6. Load lexical index
        lexical_path = index_dir / "lexical.json"
        lexical_data = json.loads(lexical_path.read_text(encoding="utf-8"))
        lexical_index = self._deserialize_lexical(lexical_data, manifest)

        return dense_index, lexical_index, manifest

    def load_with_resolver(
        self, index_id: str
    ) -> tuple[FaissDenseIndex, BM25LexicalIndex, IndexManifest, PersistentChunkResolver]:
        """Load and validate index artifacts, returning dense, lexical, manifest, and resolver.

        Enforces all IndexRepository integrity checks and verifies chunks.jsonl alignment
        before constructing PersistentChunkResolver.
        """
        dense_index, lexical_index, manifest = self.load(index_id)
        index_dir = self._base_path / index_id
        chunks_path = index_dir / "chunks.jsonl"
        if "chunks.jsonl" not in manifest.artifact_checksums or not chunks_path.is_file():
            raise IndexIntegrityError(
                f"Index '{index_id}' is missing required 'chunks.jsonl' artifact."
            )

        from clinsearch.retrieval.persistent_resolver import PersistentChunkResolver

        resolver = PersistentChunkResolver.from_chunks_file(chunks_path)
        return dense_index, lexical_index, manifest, resolver

    def load_resolver(self, index_id: str) -> PersistentChunkResolver:
        """Load and return only the verified PersistentChunkResolver for an index."""
        _, _, _, resolver = self.load_with_resolver(index_id)
        return resolver

    def exists(self, index_id: str) -> bool:
        """Check whether an index directory exists."""
        return (self._base_path / index_id).exists()

    def _serialize_lexical(self, index: BM25LexicalIndex) -> dict[str, Any]:
        """Serialize BM25LexicalIndex to JSON-compatible dict."""
        serialized_inverted: dict[str, list[list[int]]] = {}
        for term, postings in index.inverted_index.items():
            serialized_inverted[term] = [[idx, tf] for idx, tf in postings]

        return {
            "tokenizer_version": index.tokenizer_version,
            "bm25_k1": index.k1,
            "bm25_b": index.b,
            "total_chunks": index.total_chunks,
            "avg_chunk_length": index.avg_chunk_length,
            "chunk_ids": list(index.chunk_ids),
            "chunk_lengths": list(index.chunk_lengths),
            "inverted_index": serialized_inverted,
        }

    def _deserialize_lexical(
        self,
        data: dict[str, Any],
        manifest: IndexManifest,
    ) -> BM25LexicalIndex:
        """Deserialize BM25LexicalIndex from JSON dict with manifest cross-validation."""
        tok_ver = data.get("tokenizer_version")
        if tok_ver != manifest.lexical_tokenizer_version:
            raise IndexIntegrityError(
                f"Lexical tokenizer version '{tok_ver}' does not match "
                f"manifest version '{manifest.lexical_tokenizer_version}'."
            )

        data_k1 = data.get("bm25_k1")
        data_b = data.get("bm25_b")
        if data_k1 != manifest.bm25_k1 or data_b != manifest.bm25_b:
            raise IndexIntegrityError("BM25 parameters mismatch between lexical.json and manifest.")

        chunk_ids = tuple(str(x) for x in data["chunk_ids"])
        chunk_lengths = tuple(int(x) for x in data["chunk_lengths"])

        # Reconstruct inverted index
        inverted_index: dict[str, list[tuple[int, int]]] = {}
        for term, postings in data["inverted_index"].items():
            inverted_index[term] = [(int(p[0]), int(p[1])) for p in postings]

        tokenizer = BiomedicalTokenizer()

        return BM25LexicalIndex(
            chunk_ids=chunk_ids,
            chunk_lengths=chunk_lengths,
            avg_chunk_length=float(data["avg_chunk_length"]),
            total_chunks=int(data["total_chunks"]),
            inverted_index=inverted_index,
            tokenizer=tokenizer,
            k1=float(data_k1),
            b=float(data_b),
        )

    def _validate_manifest_fields(self, manifest: IndexManifest) -> None:
        """Validate that required provenance fields are present and valid."""
        if not manifest.embedding_fingerprint:
            raise IndexIntegrityError("Missing embedding_fingerprint in manifest.")
        if not manifest.chunking_fingerprint:
            raise IndexIntegrityError("Missing chunking_fingerprint in manifest.")
        if not manifest.corpus_snapshot_digest:
            raise IndexIntegrityError("Missing corpus_snapshot_digest in manifest.")
        if not manifest.lexical_tokenizer_version:
            raise IndexIntegrityError("Missing lexical_tokenizer_version in manifest.")
        if manifest.bm25_k1 <= 0:
            raise IndexIntegrityError(f"bm25_k1 must be positive, got {manifest.bm25_k1}.")
        if manifest.bm25_b < 0 or manifest.bm25_b > 1:
            raise IndexIntegrityError(f"bm25_b must be in [0, 1], got {manifest.bm25_b}.")
