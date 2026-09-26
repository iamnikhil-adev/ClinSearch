"""PMID normalization and deterministic batch chunking for PubMed EFetch."""

import re
from collections.abc import Sequence
from typing import Any

# Canonical PMID pattern: unbounded positive decimal integer with no leading zeros
_PMID_RE = re.compile(r"^[1-9]\d*$")

DEFAULT_BATCH_SIZE: int = 200
MAX_BATCH_SIZE: int = 500


def normalize_pmid(v: Any) -> str:
    """Normalize and validate a PubMed Identifier (PMID).

    Strips leading/trailing whitespace, strips optional case-insensitive 'PMID:'
    prefix, and validates that the remainder is an unbounded positive decimal integer.

    Parameters
    ----------
    v : Any
        Input identifier candidate (string or convertible to string).

    Returns
    -------
    str
        Canonical numeric PMID string.

    Raises
    ------
    ValueError
        If the input is empty, contains whitespace, or does not match positive decimal syntax.
    """
    if v is None:
        raise ValueError("PMID must not be None.")

    clean = str(v).strip()
    if not clean:
        raise ValueError("PMID must not be empty.")

    if clean.upper().startswith("PMID:"):
        clean = clean[5:].strip()

    if not _PMID_RE.match(clean):
        raise ValueError(
            f"Invalid PMID '{clean}': must be an unbounded positive decimal integer "
            "with no leading zeros or non-numeric characters."
        )

    return clean


def chunk_pmids(
    pmids: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[tuple[str, ...]]:
    """Partition a sequence of PMIDs into deterministic, ordered batches.

    This low-level function preserves caller input order and duplicates exactly.
    Deduplication, if desired, is an orchestration concern.

    Parameters
    ----------
    pmids : Sequence[str]
        Input sequence of PMID strings.
    batch_size : int, default 200
        Maximum number of PMIDs per batch (must be between 1 and MAX_BATCH_SIZE).

    Returns
    -------
    list[tuple[str, ...]]
        List of immutable tuples containing PMIDs. Empty input returns an empty list.

    Raises
    ------
    ValueError
        If batch_size < 1 or batch_size > MAX_BATCH_SIZE.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be strictly positive (got {batch_size}).")
    if batch_size > MAX_BATCH_SIZE:
        raise ValueError(
            f"batch_size ({batch_size}) exceeds maximum configured limit ({MAX_BATCH_SIZE})."
        )

    if not pmids:
        return []

    batches: list[tuple[str, ...]] = []
    total = len(pmids)
    for i in range(0, total, batch_size):
        batch = tuple(pmids[i : i + batch_size])
        batches.append(batch)

    return batches
