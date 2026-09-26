"""FAISS IndexFlatIP dense vector index with deterministic search.

Uses inner product on L2-normalized vectors to compute cosine similarity.
Enforces normalization invariant at build time — M2.4 never silently
normalizes vectors. M2.3 owns embedding semantics and normalization.
"""

from __future__ import annotations

from typing import Any, cast

import faiss
import numpy as np

from clinsearch.data.embeddings.models import EmbeddingBatch, QueryEmbedding
from clinsearch.data.indexing.exceptions import (
    IncompatibleIndexError,
    IndexBuildError,
)
from clinsearch.data.indexing.models import DenseCandidate


class FaissDenseIndex:
    """FAISS IndexFlatIP wrapper with chunk ID mapping and deterministic search.

    Build-time invariants:
        - ``EmbeddingBatch.normalized == True`` (normalization invariant).
        - All vectors are finite (no NaN, ±inf).
        - No zero-norm vectors.
        - All chunk_ids are unique.
        - ``vectors.dtype == np.float32``.
        - ``vectors.ndim == 2``.

    Search-time invariants:
        - Query ``config_fingerprint`` must match index ``embedding_fingerprint``.
        - Query must be normalized.
        - Query vector must be finite and correctly dimensioned.
        - Deterministic tie-breaking: score descending, chunk_id ascending.
    """

    def __init__(
        self,
        faiss_index: Any,
        chunk_ids: tuple[str, ...],
        embedding_fingerprint: str,
        dimension: int,
    ) -> None:
        self._faiss_index = faiss_index
        self._chunk_ids = chunk_ids
        self._chunk_id_to_row: dict[str, int] = {cid: i for i, cid in enumerate(chunk_ids)}
        self._embedding_fingerprint = embedding_fingerprint
        self._dimension = dimension

    @classmethod
    def build(
        cls,
        embedding_batch: EmbeddingBatch,
    ) -> FaissDenseIndex:
        """Build a FAISS IndexFlatIP directly from authoritative EmbeddingBatch.

        Args:
            embedding_batch: Authoritative M2.3 embedding batch object.

        Returns:
            Populated ``FaissDenseIndex`` ready for search.

        Raises:
            IncompatibleIndexError: If vectors are not normalized.
            IndexBuildError: For invalid shapes, dtypes, non-finite values,
                zero-norm vectors, or duplicate chunk IDs.
        """
        chunk_ids = embedding_batch.chunk_ids
        vectors = embedding_batch.vectors
        embedding_fingerprint = embedding_batch.config_fingerprint
        normalized = embedding_batch.normalized

        # 1. Validate normalization invariant
        if not normalized:
            raise IncompatibleIndexError(
                "Dense index build requires normalized embedding vectors "
                "(EmbeddingBatch.normalized == True). "
                "M2.3 owns normalization; M2.4 does not silently normalize."
            )

        # 2. Validate vector shape and dtype
        if vectors.ndim != 2:
            raise IndexBuildError(f"Vectors must be a 2D matrix, got ndim={vectors.ndim}.")
        if vectors.dtype != np.float32:
            raise IndexBuildError(f"Vectors must be float32, got dtype={vectors.dtype}.")
        if len(chunk_ids) != vectors.shape[0]:
            raise IndexBuildError(
                f"chunk_ids count ({len(chunk_ids)}) does not match "
                f"vector row count ({vectors.shape[0]})."
            )

        # 3. Validate numerical values
        if vectors.size > 0:
            if not bool(np.isfinite(vectors).all()):
                raise IndexBuildError("Non-finite values (NaN/inf) detected in embedding vectors.")
            norms = cast(np.ndarray, np.linalg.norm(vectors, axis=1))
            if bool(np.any(norms == 0.0)):
                raise IndexBuildError("Zero-norm vectors detected in embedding vectors.")

        # 4. Validate chunk ID uniqueness
        seen: set[str] = set()
        for cid in chunk_ids:
            if cid in seen:
                raise IndexBuildError(f"Duplicate chunk_id: '{cid}'.")
            seen.add(cid)

        # 5. Build FAISS index
        dimension = embedding_batch.dimension
        index = faiss.IndexFlatIP(dimension)
        if vectors.shape[0] > 0:
            # Ensure contiguous C-order float32 array for FAISS
            vectors_contiguous = np.ascontiguousarray(vectors, dtype=np.float32)
            index.add(vectors_contiguous)

        return cls(
            faiss_index=index,
            chunk_ids=chunk_ids,
            embedding_fingerprint=embedding_fingerprint,
            dimension=dimension,
        )

    def search(
        self,
        query: QueryEmbedding,
        top_k: int = 10,
    ) -> tuple[DenseCandidate, ...]:
        """Search for top-k nearest neighbors with deterministic tie-breaking.

        Retrieves all N candidates from the exact brute-force index, maps
        integer row IDs to chunk_ids, sorts deterministically (score descending,
        chunk_id ascending), and takes the top_k results. This guarantees
        reproducible results regardless of FAISS's internal tie ordering.

        Args:
            query: Authoritative QueryEmbedding object.
            top_k: Number of top candidates to return (must be >= 1).

        Returns:
            Ordered tuple of ``DenseCandidate`` with 1-based rank positions.

        Raises:
            ValueError: If ``top_k < 1``.
            IncompatibleIndexError: On fingerprint, normalization, dimension,
                or numerical validation failures.
        """
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")

        query_config_fingerprint = query.config_fingerprint
        query_normalized = query.normalized
        query_vector = query.vector

        # Validate query fingerprint compatibility
        if query_config_fingerprint != self._embedding_fingerprint:
            raise IncompatibleIndexError(
                f"Query embedding fingerprint '{query_config_fingerprint}' does not "
                f"match index embedding fingerprint '{self._embedding_fingerprint}'."
            )

        # Validate query normalization
        if not query_normalized:
            raise IncompatibleIndexError(
                "Dense search requires normalized query vector (normalized=True)."
            )

        # Validate query vector shape and dtype
        if query_vector.ndim != 1:
            raise IncompatibleIndexError(f"Query vector must be 1D, got ndim={query_vector.ndim}.")
        if query_vector.shape[0] != self._dimension:
            raise IncompatibleIndexError(
                f"Query dimension {query_vector.shape[0]} does not match "
                f"index dimension {self._dimension}."
            )

        # Validate query numerical values
        if not bool(np.isfinite(query_vector).all()):
            raise IncompatibleIndexError("Non-finite values (NaN/inf) detected in query vector.")

        # Empty index → empty results
        ntotal: int = int(self._faiss_index.ntotal)
        if ntotal == 0:
            return ()

        # Retrieve ALL candidates for deterministic tie-breaking
        query_matrix = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        scores_arr, indices_arr = self._faiss_index.search(query_matrix, ntotal)

        # Map to (chunk_id, score) pairs
        candidates: list[tuple[str, float]] = []
        for i in range(ntotal):
            row_idx = int(indices_arr[0][i])
            if row_idx < 0:
                continue
            score = float(scores_arr[0][i])
            chunk_id = self._chunk_ids[row_idx]
            candidates.append((chunk_id, score))

        # Deterministic sort: score descending, chunk_id ascending
        candidates.sort(key=lambda x: (-x[1], x[0]))

        # Take top_k
        candidates = candidates[:top_k]

        # Assign 1-based ranks
        return tuple(
            DenseCandidate(chunk_id=cid, score=score, rank=rank + 1)
            for rank, (cid, score) in enumerate(candidates)
        )

    @property
    def dimension(self) -> int:
        """Vector embedding dimensionality."""
        return self._dimension

    @property
    def ntotal(self) -> int:
        """Total number of indexed vectors."""
        return int(self._faiss_index.ntotal)

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        """Ordered chunk IDs corresponding to FAISS row indices."""
        return self._chunk_ids

    @property
    def embedding_fingerprint(self) -> str:
        """16-character embedding config fingerprint stored with this index."""
        return self._embedding_fingerprint

    @property
    def faiss_index(self) -> Any:
        """Underlying FAISS index object."""
        return self._faiss_index
