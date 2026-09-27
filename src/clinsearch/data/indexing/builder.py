"""Snapshot-bound persistent hybrid index builder."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from clinsearch.data.chunking.chunker import BiomedicalChunker
from clinsearch.data.corpus._serialization import (
    compute_document_content_hash,
    compute_snapshot_digest,
)
from clinsearch.data.corpus.exceptions import CorpusIntegrityError
from clinsearch.data.embeddings.models import EmbeddingConfig
from clinsearch.data.embeddings.service import EmbeddingService
from clinsearch.data.indexing.exceptions import IndexBuildError
from clinsearch.data.indexing.models import IndexConfig
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.service import HybridIndexService

if TYPE_CHECKING:
    from clinsearch.data.corpus.repository import DocumentCorpus
    from clinsearch.data.embeddings.protocols import EmbeddingProviderProtocol
    from clinsearch.data.models import BiomedicalDocument


def build_persistent_index(
    corpus: DocumentCorpus,
    snapshot_id: str,
    output_dir: Path | str,
    index_id: str | None = None,
    embedder: EmbeddingProviderProtocol | None = None,
    chunker: BiomedicalChunker | None = None,
    config: IndexConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    overwrite: bool = False,
) -> Path:
    """Build and atomically persist a hybrid index strictly bound to a corpus snapshot.

    This function never iterates over the mutable corpus generically; it resolves
    and partitions only the exact documents recorded in the verified snapshot manifest.

    Parameters
    ----------
    corpus : DocumentCorpus
        Corpus containing the source documents.
    snapshot_id : str
        Immutable snapshot identifier.
    output_dir : Path | str
        Base directory where the index will be installed.
    index_id : str | None, default=None
        Optional directory/index identifier. If None, the deterministic 16-character
        build_identity.index_id is used.
    embedder : EmbeddingProviderProtocol
        Embedder implementing chunk embedding.
    chunker : BiomedicalChunker | None, default=None
        Chunker instance. If None, standard BiomedicalChunker() is used.
    config : IndexConfig | None, default=None
        Index configuration. If None, default IndexConfig() is used.
    embedding_config : EmbeddingConfig | None, default=None
        Embedding configuration. If None, default EmbeddingConfig() is used.
    overwrite : bool, default=False
        Whether to overwrite an existing index directory.

    Returns
    -------
    Path
        Absolute path to the installed index directory.

    Raises
    ------
    CorpusIntegrityError
        If snapshot verification fails or referenced documents are missing/altered.
    IndexBuildError
        If snapshot produces no documents or chunks, or embedding fails.
    """
    if embedder is None:
        raise ValueError("embedder must be provided to build_persistent_index.")

    # 1. Retrieve and strictly verify snapshot manifest
    snapshot_manifest = corpus.get_snapshot(snapshot_id)

    # Verify all snapshot documents are present and their content hashes match
    snapshot_docs: list[BiomedicalDocument] = []
    for entry in snapshot_manifest.documents:
        if entry.document_id not in corpus:
            raise CorpusIntegrityError(
                f"Snapshot document '{entry.document_id}' missing from corpus storage."
            )
        doc = corpus.get(entry.document_id)
        current_hash = compute_document_content_hash(doc)
        if current_hash != entry.content_hash:
            raise CorpusIntegrityError(
                f"Snapshot document '{entry.document_id}' content hash mismatch: "
                f"expected {entry.content_hash}, got {current_hash}."
            )
        snapshot_docs.append(doc)

    computed_digest = compute_snapshot_digest(snapshot_manifest.documents)
    if computed_digest != snapshot_manifest.snapshot_digest:
        raise CorpusIntegrityError(
            f"Snapshot digest corrupted for '{snapshot_id}': "
            f"expected {snapshot_manifest.snapshot_digest}, got {computed_digest}."
        )

    if not snapshot_docs:
        raise IndexBuildError(f"Snapshot '{snapshot_id}' contains zero documents.")

    # 2. Chunk ONLY snapshot documents in strict manifest order
    active_chunker = chunker or BiomedicalChunker()
    chunks = tuple(active_chunker.chunk_documents(snapshot_docs))

    if not chunks:
        raise IndexBuildError(f"Snapshot '{snapshot_id}' yielded zero document chunks.")

    # 3. Generate embeddings
    active_embedding_config = embedding_config or EmbeddingConfig()
    embedding_service = EmbeddingService(provider=embedder, config=active_embedding_config)
    embedding_batch = embedding_service.embed_chunks(chunks)

    # 4. Build dense and lexical index structures
    active_index_config = config or IndexConfig()
    repo = IndexRepository(base_path=Path(output_dir))
    service = HybridIndexService(repository=repo)

    dense_index, lexical_index, manifest = service.build(
        chunks=chunks,
        embedding_batch=embedding_batch,
        index_config=active_index_config,
        corpus_snapshot_id=snapshot_manifest.snapshot_id,
        corpus_snapshot_digest=snapshot_manifest.snapshot_digest,
        chunking_fingerprint=active_chunker.config.fingerprint,
    )

    if index_id is not None and index_id.strip():
        target_index_id = index_id.strip()
        manifest = manifest.model_copy(update={"index_id": target_index_id})

    # 5. Atomically persist all 4 artifacts (dense, lexical, chunk_ids, chunks.jsonl) + manifest
    installed_path = repo.save(
        dense_index=dense_index,
        lexical_index=lexical_index,
        manifest=manifest,
        overwrite=overwrite,
        chunks=chunks,
    )

    return installed_path
