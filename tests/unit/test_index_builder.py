"""Unit tests for snapshot-bound persistent index builder."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from clinsearch.data.corpus.exceptions import CorpusIntegrityError
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig
from clinsearch.data.indexing.builder import build_persistent_index
from clinsearch.data.indexing.exceptions import IndexIntegrityError
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.models import (
    AbstractSection,
    BiomedicalDocument,
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)

_FIXED_INGESTED_AT = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


def _make_doc(doc_id: str, pmid: str, title: str) -> BiomedicalDocument:
    return BiomedicalDocument(
        document_id=doc_id,
        identifiers=DocumentIdentifiers(pmid=pmid),
        title=title,
        abstract=(AbstractSection(label="METHODS", text=f"Methods description for {doc_id}."),),
        publication_date=PublicationDate(year=2023),
        provenance=Provenance(
            source="pubmed",
            schema_version="1.0.0",
            ingested_at=_FIXED_INGESTED_AT,
        ),
    )


class MockEmbeddingProvider:
    """Deterministic mock embedding provider producing normalized vectors."""

    def __init__(self, dimension: int = 768) -> None:
        self.dimension = dimension

    def embed_chunks(self, chunks, config: EmbeddingConfig) -> EmbeddingBatch:
        count = len(chunks)
        rng = np.random.default_rng(101)
        raw = rng.standard_normal((count, self.dimension)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        vectors = (raw / norms).astype(np.float32)

        return EmbeddingBatch(
            chunk_ids=tuple(c.chunk_id for c in chunks),
            vectors=vectors,
            model_id=config.document_model_id,
            model_revision=config.document_model_revision,
            config_fingerprint=config.fingerprint,
            normalized=True,
            dimension=self.dimension,
        )

    def embed_query(self, query: str, config: EmbeddingConfig):
        raise NotImplementedError


class TestIndexBuilder:
    """Test suite verifying build_persistent_index behavior and snapshot binding."""

    def test_build_persistent_index_success_and_snapshot_binding(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        doc1 = _make_doc("doc_snap_1", "10001", "Trial One")
        doc2 = _make_doc("doc_snap_2", "10002", "Trial Two")
        corpus.add(doc1)
        corpus.add(doc2)

        # Create snapshot snap_test_01
        manifest = corpus.create_snapshot(snapshot_id="snap_test_01")
        assert manifest.total_documents == 2

        # Add a 3rd document AFTER snapshot creation
        doc3 = _make_doc("doc_snap_3", "10003", "Trial Three Added Later")
        corpus.add(doc3)
        assert len(corpus) == 3

        embedder = MockEmbeddingProvider()
        index_dir = tmp_path / "indexes"

        # Build index strictly bound to snap_test_01
        installed_path = build_persistent_index(
            corpus=corpus,
            snapshot_id="snap_test_01",
            output_dir=index_dir,
            index_id="idx_snap_01",
            embedder=embedder,
        )

        assert installed_path == index_dir / "idx_snap_01"
        assert (installed_path / "manifest.json").is_file()
        assert (installed_path / "dense.faiss").is_file()
        assert (installed_path / "lexical.json").is_file()
        assert (installed_path / "chunk_ids.json").is_file()
        assert (installed_path / "chunks.jsonl").is_file()

        # Load and verify manifest provenance
        manifest_data = json.loads((installed_path / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_data["index_id"] == "idx_snap_01"
        assert manifest_data["corpus_snapshot_id"] == "snap_test_01"
        assert manifest_data["corpus_snapshot_digest"] == manifest.snapshot_digest
        assert "chunks.jsonl" in manifest_data["artifact_checksums"]

        # Verify only 2 documents were chunked (doc3 was excluded!)
        chunks_raw = (installed_path / "chunks.jsonl").read_text(encoding="utf-8").strip()
        chunk_lines = chunks_raw.split("\n")
        chunk_docs = {json.loads(line)["document_id"] for line in chunk_lines}
        assert chunk_docs == {"doc_snap_1", "doc_snap_2"}
        assert "doc_snap_3" not in chunk_docs

        # Verify loading with resolver works
        repo = IndexRepository(base_path=index_dir)
        dense, lexical, loaded_manifest, resolver = repo.load_with_resolver("idx_snap_01")
        assert loaded_manifest.index_id == "idx_snap_01"
        assert len(resolver) == len(chunk_lines)

        # Resolve first chunk
        first_cid = json.loads(chunk_lines[0])["chunk_id"]
        res = resolver.resolve([first_cid])
        assert res[first_cid].chunk_id == first_cid

    def test_build_persistent_index_corrupt_snapshot_aborts(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        doc1 = _make_doc("doc_snap_1", "10001", "Trial One")
        corpus.add(doc1)
        corpus.create_snapshot(snapshot_id="snap_corrupt_test")

        # Corrupt the document in storage
        corpus.delete("doc_snap_1")
        doc1_tampered = _make_doc("doc_snap_1", "10001", "Tampered Title")
        corpus.add(doc1_tampered)

        embedder = MockEmbeddingProvider()
        with pytest.raises(CorpusIntegrityError, match="content hash mismatch"):
            build_persistent_index(
                corpus=corpus,
                snapshot_id="snap_corrupt_test",
                output_dir=tmp_path / "indexes",
                index_id="idx_corrupt",
                embedder=embedder,
            )

    def test_load_with_tampered_chunks_raises_integrity_error(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        doc1 = _make_doc("doc_1", "1001", "Trial")
        corpus.add(doc1)
        corpus.create_snapshot(snapshot_id="snap_tamper")

        embedder = MockEmbeddingProvider()
        index_dir = tmp_path / "indexes"
        build_persistent_index(
            corpus=corpus,
            snapshot_id="snap_tamper",
            output_dir=index_dir,
            index_id="idx_tamper",
            embedder=embedder,
        )

        # Tamper with chunks.jsonl
        chunks_file = index_dir / "idx_tamper" / "chunks.jsonl"
        chunks_file.write_text("corrupted content\n", encoding="utf-8")

        repo = IndexRepository(base_path=index_dir)
        with pytest.raises(IndexIntegrityError, match="Checksum mismatch for chunks.jsonl"):
            repo.load_with_resolver("idx_tamper")

    def test_load_missing_chunks_artifact_raises(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        doc1 = _make_doc("doc_1", "1001", "Trial")
        corpus.add(doc1)
        corpus.create_snapshot(snapshot_id="snap_missing")

        embedder = MockEmbeddingProvider()
        index_dir = tmp_path / "indexes"
        build_persistent_index(
            corpus=corpus,
            snapshot_id="snap_missing",
            output_dir=index_dir,
            index_id="idx_missing",
            embedder=embedder,
        )

        # Remove chunks.jsonl
        chunks_file = index_dir / "idx_missing" / "chunks.jsonl"
        chunks_file.unlink()

        repo = IndexRepository(base_path=index_dir)
        with pytest.raises(IndexIntegrityError, match="Missing artifact file: chunks.jsonl"):
            repo.load_with_resolver("idx_missing")

    def test_missing_embedder_raises_value_error(self, tmp_path: Path) -> None:
        corpus = DocumentCorpus(corpus_dir=tmp_path / "corpus")
        with pytest.raises(ValueError, match="embedder must be provided"):
            build_persistent_index(
                corpus=corpus,
                snapshot_id="snap_any",
                output_dir=tmp_path / "indexes",
                index_id="idx_any",
                embedder=None,
            )
