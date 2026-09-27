"""Hybrid index service orchestrating dense and lexical index operations.

Validates normalization invariants, fingerprint compatibility, snapshot presence,
and chunk/embedding alignment before building. Delegates persistence to IndexRepository.
Returns independent dense and lexical candidate lists without score fusion (M3 scope).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from clinsearch.data.chunking.models import DocumentChunk
from clinsearch.data.embeddings.models import EmbeddingBatch, QueryEmbedding
from clinsearch.data.indexing.dense import FaissDenseIndex
from clinsearch.data.indexing.exceptions import (
    IncompatibleIndexError,
    IndexBuildError,
)
from clinsearch.data.indexing.lexical import BM25LexicalIndex
from clinsearch.data.indexing.models import (
    DenseCandidate,
    IndexBuildIdentity,
    IndexConfig,
    IndexManifest,
    LexicalCandidate,
)
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.tokenizer import BiomedicalTokenizer

if TYPE_CHECKING:
    from clinsearch.retrieval.persistent_resolver import PersistentChunkResolver


class HybridIndexService:
    """Orchestrates build, save, load, and dual-candidate search.

    Build flow:
        1. Validate snapshot provenance presence.
        2. Validate normalization invariant on EmbeddingBatch.
        3. Validate chunk/embedding alignment.
        4. Build FaissDenseIndex directly from EmbeddingBatch.
        5. Build BM25LexicalIndex from chunk texts.
        6. Create IndexManifest with deterministic index_id.

    Search flow:
        1. Validate QueryEmbedding fingerprint against index manifest.
        2. Execute independent dense and lexical searches.
        3. Return dual candidate tuples (no score fusion).
    """

    def __init__(self, repository: IndexRepository) -> None:
        self._repository = repository

    def build(
        self,
        chunks: Sequence[DocumentChunk],
        embedding_batch: EmbeddingBatch,
        index_config: IndexConfig,
        corpus_snapshot_id: str,
        corpus_snapshot_digest: str,
        chunking_fingerprint: str,
    ) -> tuple[FaissDenseIndex, BM25LexicalIndex, IndexManifest]:
        """Build dense and lexical indexes from chunks and embeddings.

        Args:
            chunks: Ordered sequence of document chunks.
            embedding_batch: Authoritative embedding vectors for the chunks.
            index_config: Index semantic configuration.
            corpus_snapshot_id: Upstream-verified corpus snapshot ID.
            corpus_snapshot_digest: Upstream-verified SHA-256 corpus snapshot digest.
            chunking_fingerprint: 16-character chunking config fingerprint.

        Returns:
            Tuple of (FaissDenseIndex, BM25LexicalIndex, IndexManifest).

        Raises:
            IndexBuildError: If snapshot provenance is missing/empty or chunk IDs mismatch.
            IncompatibleIndexError: If embeddings are not normalized.
        """
        # Validate snapshot provenance presence
        if not corpus_snapshot_id or not corpus_snapshot_id.strip():
            raise IndexBuildError("corpus_snapshot_id must be a non-empty string.")
        if not corpus_snapshot_digest or not corpus_snapshot_digest.strip():
            raise IndexBuildError("corpus_snapshot_digest must be a non-empty string.")

        # Validate normalization invariant
        if not embedding_batch.normalized:
            raise IncompatibleIndexError(
                "Dense index build requires normalized embedding vectors "
                "(EmbeddingBatch.normalized == True)."
            )

        # Validate chunk/embedding alignment
        chunk_ids = tuple(c.chunk_id for c in chunks)
        if chunk_ids != embedding_batch.chunk_ids:
            raise IndexBuildError(
                "Chunk IDs from DocumentChunks do not match EmbeddingBatch chunk_ids."
            )

        # Build dense index directly from EmbeddingBatch
        dense_index = FaissDenseIndex.build(embedding_batch=embedding_batch)

        # Build lexical index
        tokenizer = BiomedicalTokenizer()
        chunk_texts = tuple(c.text for c in chunks)
        lexical_index = BM25LexicalIndex.build(
            chunk_ids=chunk_ids,
            chunk_texts=chunk_texts,
            tokenizer=tokenizer,
            k1=index_config.bm25_k1,
            b=index_config.bm25_b,
        )

        # Construct build identity and manifest
        build_identity = IndexBuildIdentity(
            corpus_snapshot_digest=corpus_snapshot_digest,
            chunking_fingerprint=chunking_fingerprint,
            embedding_fingerprint=embedding_batch.config_fingerprint,
            index_config_fingerprint=index_config.fingerprint,
        )

        manifest = IndexManifest(
            index_id=build_identity.index_id,
            algorithm_version=index_config.algorithm_version,
            corpus_snapshot_id=corpus_snapshot_id,
            corpus_snapshot_digest=corpus_snapshot_digest,
            chunking_fingerprint=chunking_fingerprint,
            embedding_fingerprint=embedding_batch.config_fingerprint,
            embedding_dimension=embedding_batch.dimension,
            total_indexed_chunks=len(chunks),
            dense_index_type=index_config.dense_index_type,
            similarity_metric=index_config.similarity_metric,
            lexical_tokenizer_version=index_config.lexical_tokenizer_version,
            bm25_k1=index_config.bm25_k1,
            bm25_b=index_config.bm25_b,
            index_config_fingerprint=index_config.fingerprint,
            created_at=datetime.now(UTC),
            artifact_checksums={},  # Filled by repository.save()
        )

        return dense_index, lexical_index, manifest

    def save(
        self,
        dense_index: FaissDenseIndex,
        lexical_index: BM25LexicalIndex,
        manifest: IndexManifest,
        overwrite: bool = False,
        chunks: Sequence[DocumentChunk] | None = None,
    ) -> Path:
        """Persist index artifacts to disk via IndexRepository.

        Args:
            dense_index: Built FAISS dense index.
            lexical_index: Built BM25 lexical index.
            manifest: Index provenance manifest.
            overwrite: If True, replace existing index using safe replacement protocol.
            chunks: Optional complete chunk records to persist to chunks.jsonl.

        Returns:
            Path to the persisted index directory.
        """
        return self._repository.save(
            dense_index, lexical_index, manifest, overwrite=overwrite, chunks=chunks
        )

    def load(self, index_id: str) -> tuple[FaissDenseIndex, BM25LexicalIndex, IndexManifest]:
        """Load index artifacts from disk via IndexRepository.

        Args:
            index_id: 16-character deterministic index identity.

        Returns:
            Tuple of (FaissDenseIndex, BM25LexicalIndex, IndexManifest).
        """
        return self._repository.load(index_id)

    def load_with_resolver(
        self, index_id: str
    ) -> tuple[FaissDenseIndex, BM25LexicalIndex, IndexManifest, PersistentChunkResolver]:
        """Load index artifacts and verified PersistentChunkResolver from disk."""
        return self._repository.load_with_resolver(index_id)

    def load_resolver(self, index_id: str) -> PersistentChunkResolver:
        """Load verified PersistentChunkResolver for an index."""
        return self._repository.load_resolver(index_id)

    def search(
        self,
        dense_index: FaissDenseIndex,
        lexical_index: BM25LexicalIndex,
        manifest: IndexManifest,
        query: QueryEmbedding,
        top_k: int = 10,
    ) -> tuple[tuple[DenseCandidate, ...], tuple[LexicalCandidate, ...]]:
        """Execute dual-candidate search without score fusion using QueryEmbedding.

        Dense and lexical results are returned as separate, independent
        candidate lists. The upstream retrieval layer (M3) decides how
        to combine them.

        Args:
            dense_index: Loaded FAISS dense index.
            lexical_index: Loaded BM25 lexical index.
            manifest: Index provenance manifest for fingerprint validation.
            query: Authoritative QueryEmbedding object with vector and text.
            top_k: Number of top candidates per search type.

        Returns:
            Tuple of (dense_candidates, lexical_candidates).

        Raises:
            IncompatibleIndexError: On fingerprint or normalization mismatch.
        """
        # Validate query fingerprint against index
        if query.config_fingerprint != manifest.embedding_fingerprint:
            raise IncompatibleIndexError(
                f"Query embedding fingerprint '{query.config_fingerprint}' "
                f"does not match index embedding fingerprint "
                f"'{manifest.embedding_fingerprint}'."
            )

        # Dense search using QueryEmbedding
        dense_results = dense_index.search(
            query=query,
            top_k=top_k,
        )

        # Lexical search using QueryEmbedding query_text
        lexical_results = lexical_index.search(
            query_text=query.query_text,
            top_k=top_k,
        )

        return dense_results, lexical_results
