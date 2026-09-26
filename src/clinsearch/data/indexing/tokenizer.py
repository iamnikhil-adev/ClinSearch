"""Deterministic biomedical tokenizer for lexical indexing."""

from __future__ import annotations

import re


class BiomedicalTokenizer:
    r"""Deterministic lowercase regex tokenizer for biomedical text.

    Algorithm:
        1. Convert input text to lowercase.
        2. Extract all token sequences matching the Python regex pattern ``\w+``.
        3. Return tokens as an ordered ``tuple[str, ...]``.

    Python ``\w`` matches ``[a-zA-Z0-9_]`` plus Unicode word characters.
    No stemming, stopword removal, lemmatization, synonym expansion, or
    ontology expansion is performed.

    Concrete behavioral examples:
        - ``"COVID-19 treatment with Paxlovid"``
          → ``("covid", "19", "treatment", "with", "paxlovid")``
        - ``"TP53"`` → ``("tp53",)``
        - ``"Paxlovid."`` → ``("paxlovid",)``
        - ``"IL-6 receptor"`` → ``("il", "6", "receptor")``
        - ``"p53_mutation"`` → ``("p53_mutation",)``
        - ``""`` → ``()``
        - ``"..."`` → ``()``
        - ``"   "`` → ``()``

    The exact regex and lowercasing behavior are part of the version contract.
    Changing tokenizer behavior requires a new ``VERSION``.
    """

    VERSION: str = "1.0.0"
    _PATTERN: re.Pattern[str] = re.compile(r"\w+")

    def tokenize(self, text: str) -> tuple[str, ...]:
        r"""Extract lowercase tokens from text using ``\w+`` regex pattern.

        Args:
            text: Input text string to tokenize.

        Returns:
            Ordered tuple of lowercase token strings. Empty tuple if the
            input produces no tokens (empty, whitespace-only, or
            punctuation-only strings).
        """
        return tuple(self._PATTERN.findall(text.lower()))

    @property
    def version(self) -> str:
        """Return the tokenizer version string."""
        return self.VERSION
