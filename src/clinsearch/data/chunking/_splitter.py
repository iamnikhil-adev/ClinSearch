"""Deterministic sentence boundary splitting and word boundary snapping.

Provides boundary detection tailored for biomedical prose, avoiding splits on
standard abbreviations, scientific citations, and single-letter initials.
"""

from __future__ import annotations

import re

# Common biomedical and scientific abbreviations that should not trigger sentence boundaries
_ABBREVIATIONS = (
    "al.",
    "dr.",
    "prof.",
    "vs.",
    "i.e.",
    "e.g.",
    "fig.",
    "figs.",
    "tab.",
    "ref.",
    "refs.",
    "no.",
    "vol.",
    "approx.",
    "p.m.",
    "a.m.",
)

# Match a sentence terminator (. ? !) followed by whitespace or double newline
_TERMINATOR_RE = re.compile(r"([.?!])(?:\s+|\n+)|(?:\n\n+)")


def split_sentences_with_spans(text: str) -> list[tuple[int, int]]:
    """Split text into sentence spans (start_char, end_char).

    Returns a list of (start, end) tuples indexing directly into `text`.
    Preserves exact character offsets.
    """
    if not text:
        return []

    spans: list[tuple[int, int]] = []
    start = 0

    for match in _TERMINATOR_RE.finditer(text):
        term_char = match.group(1)

        # If terminator is a period, check for abbreviations and initials
        if term_char == ".":
            split_pos = match.start()
            prefix = text[start : split_pos + 1].strip()
            lower_prefix = prefix.lower()

            # Skip if prefix ends with any recognized abbreviation
            if any(lower_prefix.endswith(abbr) for abbr in _ABBREVIATIONS):
                continue

            # Skip if prefix ends with a single-letter initial (e.g. "J." or "A.")
            words = prefix.split()
            if words:
                last_word = words[-1]
                if len(last_word) == 2 and last_word[0].isalpha() and last_word[0].isupper():
                    continue

        # Valid sentence boundary
        end_pos = match.start() + (len(term_char) if term_char else 0)
        sent_slice = text[start:end_pos]
        stripped_len = len(sent_slice.rstrip())
        if stripped_len > 0:
            spans.append((start, start + stripped_len))
        start = match.end()

    if start < len(text):
        tail = text[start:]
        stripped_len = len(tail.rstrip())
        if stripped_len > 0:
            spans.append((start, start + stripped_len))

    return spans if spans else [(0, len(text))]


def snap_word_boundary(text: str, max_chars: int) -> int:
    """Find a deterministic split index <= max_chars snapping to the last whitespace.

    Parameters
    ----------
    text : str
        The string to partition.
    max_chars : int
        Maximum allowed character length. Must be >= 1.

    Returns
    -------
    int
        Index at which to split text (1 <= split_idx <= max_chars).
    """
    if len(text) <= max_chars:
        return len(text)

    # Search for the last whitespace character in text[:max_chars + 1]
    candidate_window = text[:max_chars]
    last_space = candidate_window.rfind(" ")
    last_newline = candidate_window.rfind("\n")
    last_ws = max(last_space, last_newline)

    if last_ws > 0:
        return last_ws

    # Fallback if no whitespace is found: split strictly at max_chars
    return max_chars


def estimate_tokens(text: str) -> int:
    """Compute canonical deterministic token estimate: max(1, (len(text) + 2) // 4)."""
    return max(1, (len(text) + 2) // 4)
