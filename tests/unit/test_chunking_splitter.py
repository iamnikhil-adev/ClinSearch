"""Unit tests for sentence splitting, word snapping, and token estimation."""

from __future__ import annotations

from clinsearch.data.chunking._splitter import (
    estimate_tokens,
    snap_word_boundary,
    split_sentences_with_spans,
)


class TestSentenceSplitter:
    """Tests for sentence boundary detection and abbreviation immunity."""

    def test_standard_sentence_splitting(self) -> None:
        text = "This is the first sentence. This is the second sentence! Is this the third? Yes."
        spans = split_sentences_with_spans(text)
        assert len(spans) == 4

        sentences = [text[s:e] for s, e in spans]
        assert sentences[0] == "This is the first sentence."
        assert sentences[1] == "This is the second sentence!"
        assert sentences[2] == "Is this the third?"
        assert sentences[3] == "Yes."

    def test_biomedical_abbreviation_immunity(self) -> None:
        text = (
            "Patients were treated by Dr. Smith et al. vs. placebo (Fig. 1). Efficacy was proven."
        )
        spans = split_sentences_with_spans(text)
        assert len(spans) == 2

        sentences = [text[s:e] for s, e in spans]
        assert sentences[0] == "Patients were treated by Dr. Smith et al. vs. placebo (Fig. 1)."
        assert sentences[1] == "Efficacy was proven."

    def test_decimal_number_immunity(self) -> None:
        text = "Dose was 1.5 mg daily with p < 0.05. Results were statistically significant."
        spans = split_sentences_with_spans(text)
        assert len(spans) == 2
        assert text[spans[0][0] : spans[0][1]] == "Dose was 1.5 mg daily with p < 0.05."

    def test_empty_string(self) -> None:
        assert split_sentences_with_spans("") == []


class TestWordSnapping:
    """Tests for word boundary snapping."""

    def test_snaps_to_nearest_space(self) -> None:
        text = "Alpha Beta Gamma Delta"
        # max_chars=12 -> candidate "Alpha Beta G",
        # last space before 12 is at index 10 ("Alpha Beta")
        split_idx = snap_word_boundary(text, 12)
        assert split_idx == 10
        assert text[:split_idx] == "Alpha Beta"

    def test_within_limit_returns_full_length(self) -> None:
        text = "Short text"
        assert snap_word_boundary(text, 20) == len(text)

    def test_fallback_when_no_space(self) -> None:
        text = "Supercalifragilisticexpialidocious"
        # No space exists; should split strictly at max_chars
        assert snap_word_boundary(text, 10) == 10


class TestTokenEstimation:
    """Tests for canonical token estimation formula."""

    def test_canonical_formula(self) -> None:
        # formula: max(1, (len(text) + 2) // 4)
        assert estimate_tokens("") == 1
        assert estimate_tokens("a") == 1
        assert estimate_tokens("1234567890") == 3  # (10 + 2) // 4 = 3
        assert estimate_tokens("x" * 1000) == 250  # (1000 + 2) // 4 = 250
