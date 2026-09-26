"""Unit tests for BM25LexicalIndex.

Tests BM25 scoring against manually verified cases, deterministic tie-breaking,
empty/no-token query handling, and build validation.
"""

from __future__ import annotations

import math

import pytest

from clinsearch.data.indexing.exceptions import IndexBuildError
from clinsearch.data.indexing.lexical import BM25LexicalIndex
from clinsearch.data.indexing.tokenizer import BiomedicalTokenizer


@pytest.fixture()
def tokenizer() -> BiomedicalTokenizer:
    return BiomedicalTokenizer()


def _build_test_index(
    tokenizer: BiomedicalTokenizer,
    k1: float = 1.5,
    b: float = 0.75,
) -> BM25LexicalIndex:
    """Build a 3-document test index with known content."""
    chunk_ids = ("chunk_a", "chunk_b", "chunk_c")
    chunk_texts = (
        "COVID-19 treatment with Paxlovid therapy",
        "TP53 gene mutation in cancer research",
        "COVID-19 vaccine efficacy and treatment outcomes",
    )
    return BM25LexicalIndex.build(
        chunk_ids=chunk_ids,
        chunk_texts=chunk_texts,
        tokenizer=tokenizer,
        k1=k1,
        b=b,
    )


class TestBM25LexicalIndexBuild:
    """Tests for BM25LexicalIndex.build() validation."""

    def test_build_valid(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        assert index.total_chunks == 3
        assert len(index.chunk_ids) == 3
        assert index.k1 == 1.5
        assert index.b == 0.75
        assert index.tokenizer_version == "1.0.0"

    def test_build_chunk_lengths(self, tokenizer: BiomedicalTokenizer):
        """Verify token counts match expected tokenization."""
        index = _build_test_index(tokenizer)
        # "COVID-19 treatment with Paxlovid therapy" → 6 tokens
        # "TP53 gene mutation in cancer research" → 6 tokens
        # "COVID-19 vaccine efficacy and treatment outcomes" → 7 tokens
        assert index.chunk_lengths == (6, 6, 7)

    def test_build_avg_chunk_length(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        expected_avg = (6 + 6 + 7) / 3.0
        assert index.avg_chunk_length == pytest.approx(expected_avg)

    def test_build_rejects_duplicate_chunk_ids(self, tokenizer: BiomedicalTokenizer):
        with pytest.raises(IndexBuildError, match="Duplicate"):
            BM25LexicalIndex.build(
                chunk_ids=("a", "b", "a"),
                chunk_texts=("text1", "text2", "text3"),
                tokenizer=tokenizer,
            )

    def test_build_rejects_length_mismatch(self, tokenizer: BiomedicalTokenizer):
        with pytest.raises(IndexBuildError, match="does not match"):
            BM25LexicalIndex.build(
                chunk_ids=("a", "b"),
                chunk_texts=("text1",),
                tokenizer=tokenizer,
            )

    def test_build_empty_corpus(self, tokenizer: BiomedicalTokenizer):
        index = BM25LexicalIndex.build(
            chunk_ids=(),
            chunk_texts=(),
            tokenizer=tokenizer,
        )
        assert index.total_chunks == 0
        assert index.avg_chunk_length == 0.0


class TestBM25LexicalIndexSearch:
    """Tests for BM25LexicalIndex.search() behavior."""

    def test_search_returns_ranked_results(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("COVID-19 treatment", top_k=3)
        assert len(results) > 0
        assert all(r.rank == i + 1 for i, r in enumerate(results))

    def test_search_scores_descending(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("COVID-19 treatment", top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_top_k_limits_results(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("COVID-19 treatment", top_k=1)
        assert len(results) == 1

    def test_search_top_k_exceeds_total(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("COVID-19", top_k=100)
        # Only chunks containing "covid" or "19" should appear
        assert len(results) <= 3

    def test_search_empty_query(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("", top_k=5)
        assert results == ()

    def test_search_whitespace_query(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("   ", top_k=5)
        assert results == ()

    def test_search_punctuation_query(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("...", top_k=5)
        assert results == ()

    def test_search_empty_index(self, tokenizer: BiomedicalTokenizer):
        index = BM25LexicalIndex.build(
            chunk_ids=(),
            chunk_texts=(),
            tokenizer=tokenizer,
        )
        results = index.search("test query", top_k=5)
        assert results == ()

    def test_search_no_matching_terms(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("xyznonexistentterm", top_k=5)
        assert results == ()

    def test_search_rejects_top_k_zero(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        with pytest.raises(ValueError, match="top_k"):
            index.search("test", top_k=0)

    def test_search_scores_non_negative(self, tokenizer: BiomedicalTokenizer):
        index = _build_test_index(tokenizer)
        results = index.search("COVID-19 treatment vaccine", top_k=10)
        for r in results:
            assert r.score >= 0.0

    def test_deterministic_tie_breaking(self, tokenizer: BiomedicalTokenizer):
        """Tied BM25 scores must be broken by chunk_id ascending."""
        # Use identical texts to produce identical BM25 scores
        chunk_ids = ("chunk_c", "chunk_a", "chunk_b")
        chunk_texts = (
            "identical biomedical text",
            "identical biomedical text",
            "identical biomedical text",
        )
        index = BM25LexicalIndex.build(
            chunk_ids=chunk_ids,
            chunk_texts=chunk_texts,
            tokenizer=tokenizer,
        )
        results = index.search("identical biomedical text", top_k=3)
        assert results[0].chunk_id == "chunk_a"
        assert results[1].chunk_id == "chunk_b"
        assert results[2].chunk_id == "chunk_c"

    def test_bm25_score_manual_verification(self, tokenizer: BiomedicalTokenizer):
        """Verify BM25 score calculation against manual computation."""
        # Single-document corpus for easy manual verification
        chunk_ids = ("only_doc",)
        chunk_texts = ("cancer treatment therapy",)
        index = BM25LexicalIndex.build(
            chunk_ids=chunk_ids,
            chunk_texts=chunk_texts,
            tokenizer=tokenizer,
            k1=1.5,
            b=0.75,
        )

        results = index.search("cancer", top_k=1)
        assert len(results) == 1

        # Manual BM25 calculation:
        # N=1, df=1, tf=1, doc_len=3, avg_dl=3
        # IDF = ln(1 + (1 - 1 + 0.5) / (1 + 0.5)) = ln(1 + 0.5/1.5) = ln(1.333...)
        # numerator = 1 * (1.5 + 1) = 2.5
        # denominator = 1 + 1.5 * (1 - 0.75 + 0.75 * 3/3) = 1 + 1.5 = 2.5
        # score = IDF * 2.5 / 2.5 = IDF * 1.0
        expected_idf = math.log(1.0 + 0.5 / 1.5)
        expected_score = expected_idf * 1.0
        assert results[0].score == pytest.approx(expected_score, abs=1e-10)

    def test_bm25_k1_parameter_effect(self, tokenizer: BiomedicalTokenizer):
        """Different k1 values should produce different scores."""
        index_low_k1 = _build_test_index(tokenizer, k1=0.5)
        index_high_k1 = _build_test_index(tokenizer, k1=3.0)

        results_low = index_low_k1.search("COVID-19", top_k=1)
        results_high = index_high_k1.search("COVID-19", top_k=1)

        assert results_low[0].score != results_high[0].score

    def test_bm25_b_parameter_effect(self, tokenizer: BiomedicalTokenizer):
        """Different b values should produce different scores when doc lengths vary."""
        # Use documents with different lengths
        chunk_ids = ("short", "long")
        chunk_texts = (
            "cancer",
            "cancer cancer cancer cancer cancer cancer cancer cancer therapy",
        )
        index_b0 = BM25LexicalIndex.build(
            chunk_ids=chunk_ids, chunk_texts=chunk_texts, tokenizer=tokenizer, b=0.0
        )
        index_b1 = BM25LexicalIndex.build(
            chunk_ids=chunk_ids, chunk_texts=chunk_texts, tokenizer=tokenizer, b=1.0
        )

        results_b0 = index_b0.search("cancer", top_k=2)
        results_b1 = index_b1.search("cancer", top_k=2)

        # With b=0, length normalization is disabled
        # With b=1, length normalization is maximal
        scores_b0 = {r.chunk_id: r.score for r in results_b0}
        scores_b1 = {r.chunk_id: r.score for r in results_b1}
        assert scores_b0 != scores_b1
