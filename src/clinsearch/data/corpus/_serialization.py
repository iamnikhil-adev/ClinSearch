"""Canonical serialization, content hashing, and state digest computation.

Ensures byte-level determinism for document persistence and corpus snapshot verification.
This module is private to the corpus package.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from clinsearch.data.corpus.models import ManifestDocumentEntry
    from clinsearch.data.models import BiomedicalDocument


def serialize_canonical_document(document: BiomedicalDocument) -> bytes:
    """Produce deterministic UTF-8 bytes for a BiomedicalDocument.

    Procedure:
    1. Dump model via `model_dump(mode="json")` to obtain primitive types.
    2. Format JSON with sorted keys, stable minimal separators (",", ":"), and no NaN.
    3. Encode directly to UTF-8 bytes without unicode escaping (ensure_ascii=False).

    Parameters
    ----------
    document : BiomedicalDocument
        The canonical domain document to serialize.

    Returns
    -------
    bytes
        Canonical UTF-8 byte representation.
    """
    raw_dict = document.model_dump(mode="json")
    json_str = json.dumps(
        raw_dict,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return json_str.encode("utf-8")


def compute_document_content_hash(document: BiomedicalDocument) -> str:
    """Compute deterministic SHA-256 hex digest of document content.

    Parameters
    ----------
    document : BiomedicalDocument
        The canonical domain document.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest string.
    """
    canonical_bytes = serialize_canonical_document(document)
    return hashlib.sha256(canonical_bytes).hexdigest()


def normalize_source_raw_hashes(hashes: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize and deterministically order source raw artifact hashes.

    Deduplicates, strips whitespace, filters empty strings, and sorts lexicographically.

    Parameters
    ----------
    hashes : Sequence[str] | None
        Input raw hash strings.

    Returns
    -------
    tuple[str, ...]
        Sorted tuple of non-empty unique hash strings.
    """
    if not hashes:
        return ()
    cleaned = {h.strip() for h in hashes if h and h.strip()}
    return tuple(sorted(cleaned))


def compute_snapshot_digest(entries: Sequence[ManifestDocumentEntry]) -> str:
    """Compute deterministic SHA-256 state digest across all corpus documents.

    Input byte-level specification:
    For all documents sorted lexicographically by document_id:
        UTF-8 bytes of:
        f"{document_id}={content_hash}={','.join(sorted_raw_hashes)}\n"

    Concatenates all lines into a contiguous byte sequence and returns its SHA-256 hex digest.
    Empty corpus produces the SHA-256 of empty bytes.

    Parameters
    ----------
    entries : Sequence[ManifestDocumentEntry]
        Manifest entries representing documents in the corpus.

    Returns
    -------
    str
        Deterministic SHA-256 hex digest of the corpus state.
    """
    sorted_entries = sorted(entries, key=lambda e: e.document_id)
    lines: list[bytes] = []
    for entry in sorted_entries:
        raw_hashes_part = ",".join(entry.source_raw_hashes)
        line_str = f"{entry.document_id}={entry.content_hash}={raw_hashes_part}\n"
        lines.append(line_str.encode("utf-8"))

    concatenated_bytes = b"".join(lines)
    return hashlib.sha256(concatenated_bytes).hexdigest()
