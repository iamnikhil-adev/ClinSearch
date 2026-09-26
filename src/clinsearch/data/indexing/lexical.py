"""Okapi BM25 lexical index with deterministic search.

Implements the standard Okapi BM25 scoring formula with a deterministic
lowercase regex tokenizer. No stemming, stopword removal, lemmatization,
or synonym expansion. Empty/no-token queries return an empty tuple.
"""

from __future__ import annotations

import math

from clinsearch.data.indexing.exceptions import IndexBuildError
from clinsearch.data.indexing.models import LexicalCandidate
from clinsearch.data.indexing.tokenizer import BiomedicalTokenizer


class BM25LexicalIndex:
    """Okapi BM25 inverted index with deterministic search and tie-breaking.

    Build-time invariants:
        - ``chunk_ids`` and ``chunk_texts`` must have the same length.
        - All chunk_ids must be unique.

    Search-time invariants:
        - ``top_k >= 1``.
        - Empty/no-token queries return ``()``.
        - Deterministic tie-breaking: score descending, chunk_id ascending.
    """

    def __init__(
        self,
        chunk_ids: tuple[str, ...],
        chunk_lengths: tuple[int, ...],
        avg_chunk_length: float,
        total_chunks: int,
        inverted_index: dict[str, list[tuple[int, int]]],
        tokenizer: BiomedicalTokenizer,
        k1: float,
        b: float,
    ) -> None:
        self._chunk_ids = chunk_ids
        self._chunk_lengths = chunk_lengths
        self._avg_chunk_length = avg_chunk_length
        self._total_chunks = total_chunks
        self._inverted_index = inverted_index
        self._tokenizer = tokenizer
        self._k1 = k1
        self._b = b

    @classmethod
    def build(
        cls,
        chunk_ids: tuple[str, ...],
        chunk_texts: tuple[str, ...],
        tokenizer: BiomedicalTokenizer,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25LexicalIndex:
        """Build a BM25 inverted index from chunk texts.

        Args:
            chunk_ids: Ordered chunk identifiers.
            chunk_texts: Ordered chunk text content, parallel to chunk_ids.
            tokenizer: Deterministic tokenizer instance.
            k1: BM25 term frequency saturation parameter.
            b: BM25 length normalization parameter.

        Returns:
            Populated ``BM25LexicalIndex`` ready for search.

        Raises:
            IndexBuildError: For mismatched lengths or duplicate chunk IDs.
        """
        if len(chunk_ids) != len(chunk_texts):
            raise IndexBuildError(
                f"chunk_ids count ({len(chunk_ids)}) does not match "
                f"chunk_texts count ({len(chunk_texts)})."
            )

        # Validate chunk ID uniqueness
        seen: set[str] = set()
        for cid in chunk_ids:
            if cid in seen:
                raise IndexBuildError(f"Duplicate chunk_id: '{cid}'.")
            seen.add(cid)

        # Tokenize all chunks
        chunk_token_lists: list[tuple[str, ...]] = [
            tokenizer.tokenize(text) for text in chunk_texts
        ]
        chunk_lengths = tuple(len(tokens) for tokens in chunk_token_lists)

        total_chunks = len(chunk_ids)
        avg_chunk_length = sum(chunk_lengths) / total_chunks if total_chunks > 0 else 0.0

        # Build inverted index: term → [(chunk_idx, tf), ...]
        inverted_index: dict[str, list[tuple[int, int]]] = {}
        for chunk_idx, tokens in enumerate(chunk_token_lists):
            tf_counts: dict[str, int] = {}
            for token in tokens:
                tf_counts[token] = tf_counts.get(token, 0) + 1

            for term, tf in tf_counts.items():
                if term not in inverted_index:
                    inverted_index[term] = []
                inverted_index[term].append((chunk_idx, tf))

        return cls(
            chunk_ids=chunk_ids,
            chunk_lengths=chunk_lengths,
            avg_chunk_length=avg_chunk_length,
            total_chunks=total_chunks,
            inverted_index=inverted_index,
            tokenizer=tokenizer,
            k1=k1,
            b=b,
        )

    def search(self, query_text: str, top_k: int) -> tuple[LexicalCandidate, ...]:
        """Search with BM25 scoring and deterministic tie-breaking.

        For queries producing zero lexical tokens (empty string, whitespace-only,
        punctuation-only), returns an empty tuple without scoring.

        Args:
            query_text: Raw query text string.
            top_k: Number of top candidates to return (must be >= 1).

        Returns:
            Ordered tuple of ``LexicalCandidate`` with 1-based rank positions.

        Raises:
            ValueError: If ``top_k < 1``.
        """
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")

        # Tokenize query
        query_tokens = self._tokenizer.tokenize(query_text)

        # Empty/no-token query → empty results
        if not query_tokens:
            return ()

        # Empty index → empty results
        if self._total_chunks == 0:
            return ()

        # Compute BM25 scores
        scores: dict[int, float] = {}  # chunk_idx → accumulated score

        for term in set(query_tokens):
            postings = self._inverted_index.get(term)
            if postings is None:
                continue

            # IDF(t) = ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5))
            df = len(postings)
            idf = math.log(1.0 + (self._total_chunks - df + 0.5) / (df + 0.5))

            for chunk_idx, tf in postings:
                doc_len = self._chunk_lengths[chunk_idx]
                numerator = tf * (self._k1 + 1.0)
                denominator = tf + self._k1 * (
                    1.0 - self._b + self._b * doc_len / self._avg_chunk_length
                )
                term_score = idf * numerator / denominator
                scores[chunk_idx] = scores.get(chunk_idx, 0.0) + term_score

        if not scores:
            return ()

        # Convert to (chunk_id, score) pairs
        candidates = [(self._chunk_ids[idx], score) for idx, score in scores.items()]

        # Deterministic sort: score descending, chunk_id ascending
        candidates.sort(key=lambda x: (-x[1], x[0]))

        # Take top_k
        candidates = candidates[:top_k]

        # Assign 1-based ranks
        return tuple(
            LexicalCandidate(chunk_id=cid, score=score, rank=rank + 1)
            for rank, (cid, score) in enumerate(candidates)
        )

    @property
    def total_chunks(self) -> int:
        """Total number of indexed chunks."""
        return self._total_chunks

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        """Ordered chunk IDs."""
        return self._chunk_ids

    @property
    def chunk_lengths(self) -> tuple[int, ...]:
        """Token counts per chunk, parallel to chunk_ids."""
        return self._chunk_lengths

    @property
    def avg_chunk_length(self) -> float:
        """Average token count across all indexed chunks."""
        return self._avg_chunk_length

    @property
    def k1(self) -> float:
        """BM25 term frequency saturation parameter."""
        return self._k1

    @property
    def b(self) -> float:
        """BM25 length normalization parameter."""
        return self._b

    @property
    def tokenizer_version(self) -> str:
        """Version string of the tokenizer used to build this index."""
        return self._tokenizer.version

    @property
    def inverted_index(self) -> dict[str, list[tuple[int, int]]]:
        """Inverted index: term → [(chunk_idx, tf), ...]."""
        return self._inverted_index
