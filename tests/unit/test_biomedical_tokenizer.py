"""Unit tests for BiomedicalTokenizer.

Validates deterministic tokenization with all concrete behavioral examples
from the M2.4 architecture plan.
"""

from __future__ import annotations

import pytest

from clinsearch.data.indexing.tokenizer import BiomedicalTokenizer


class TestBiomedicalTokenizer:
    """Tests for the deterministic biomedical tokenizer."""

    @pytest.fixture()
    def tokenizer(self) -> BiomedicalTokenizer:
        return BiomedicalTokenizer()

    def test_version(self, tokenizer: BiomedicalTokenizer):
        assert tokenizer.version == "1.0.0"

    def test_covid_treatment(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("COVID-19 treatment with Paxlovid")
        assert result == ("covid", "19", "treatment", "with", "paxlovid")

    def test_tp53(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("TP53")
        assert result == ("tp53",)

    def test_paxlovid_with_period(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("Paxlovid.")
        assert result == ("paxlovid",)

    def test_il6_receptor(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("IL-6 receptor")
        assert result == ("il", "6", "receptor")

    def test_p53_mutation_underscore(self, tokenizer: BiomedicalTokenizer):
        """Underscore is included in \\w, so p53_mutation is a single token."""
        result = tokenizer.tokenize("p53_mutation")
        assert result == ("p53_mutation",)

    def test_empty_string(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("")
        assert result == ()

    def test_punctuation_only(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("...")
        assert result == ()

    def test_whitespace_only(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("   ")
        assert result == ()

    def test_case_insensitivity(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("BRCA1 Gene Mutation")
        assert result == ("brca1", "gene", "mutation")

    def test_mixed_punctuation(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("N-acetyl-L-cysteine (NAC)")
        assert result == ("n", "acetyl", "l", "cysteine", "nac")

    def test_determinism(self, tokenizer: BiomedicalTokenizer):
        """Same input must always produce the same tokens."""
        text = "Metformin 500mg twice daily"
        assert tokenizer.tokenize(text) == tokenizer.tokenize(text)

    def test_return_type_is_tuple(self, tokenizer: BiomedicalTokenizer):
        result = tokenizer.tokenize("test")
        assert isinstance(result, tuple)
