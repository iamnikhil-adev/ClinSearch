"""Deterministic and Windows-safe document_id to filesystem path derivation.

Maps ClinSearch canonical document_id strings to collision-safe, platform-safe
relative filesystem paths. This module is private to the corpus package.

Path derivation strategy:
1. Directory shard: First 2 hex characters of SHA-256 of document_id.
2. Hash suffix: First 16 hex characters of SHA-256 of document_id.
3. Stem: RFC 3986 percent-encoded document_id (safe="-_.").
   - If the percent-encoded stem exceeds 120 characters, it is truncated to 120 chars.
4. Final path: <shard>/<stem>__<suffix>.json

Reversibility note:
Path encoding is fully reversible only for standard-length document IDs where the
percent-encoded stem does not exceed 120 characters. For IDs whose encoded stem exceeds
the 120-character limit, the path uses a truncated stem plus deterministic SHA-256 suffix.
The full authoritative document_id remains inside the persisted DocumentEnvelope.

Windows Safety:
- Percent-encoding converts all reserved characters (<, >, :, ", /, \\, |, ?, *) into
  %XX sequences, ensuring valid filenames on Windows NTFS/FAT32 and POSIX.
- The deterministic SHA-256 suffix guarantees distinct filenames even for document IDs
  differing only in case on case-insensitive filesystems (e.g. Windows).
- Slash (/) encodes to %2F, while underscore (_) remains _, preventing collisions.
"""

from __future__ import annotations

import hashlib
import urllib.parse
from pathlib import PurePosixPath

_STEM_MAX_LENGTH = 120
_SAFE_CHARS = "-_."


def _compute_sha256_hex(val: str) -> str:
    """Compute SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(val.encode("utf-8")).hexdigest()


def document_id_to_relative_path(document_id: str) -> PurePosixPath:
    """Derive a collision-safe, platform-safe relative path from a document_id.

    Parameters
    ----------
    document_id : str
        Canonical document identity string. Must be non-empty.

    Returns
    -------
    PurePosixPath
        Relative path of form: '<shard>/<stem>__<suffix>.json'.

    Raises
    ------
    ValueError
        If document_id is empty or whitespace-only.
    """
    cleaned_id = document_id.strip()
    if not cleaned_id:
        raise ValueError("document_id must not be empty or whitespace-only.")

    full_hash = _compute_sha256_hex(cleaned_id)
    shard = full_hash[:2]
    suffix = full_hash[:16]

    encoded_stem = urllib.parse.quote(cleaned_id, safe=_SAFE_CHARS)
    if len(encoded_stem) > _STEM_MAX_LENGTH:
        encoded_stem = encoded_stem[:_STEM_MAX_LENGTH]

    filename = f"{encoded_stem}__{suffix}.json"
    return PurePosixPath(shard) / filename


def relative_path_to_document_id(relative_path: PurePosixPath | str) -> str | None:
    """Extract and decode document_id from a relative path if standard length.

    Returns None if the path represents a truncated long document ID or invalid format.
    The authoritative document_id should always be retrieved from the DocumentEnvelope.

    Parameters
    ----------
    relative_path : PurePosixPath | str
        Relative path to a document envelope.

    Returns
    -------
    str | None
        Decoded document_id or None if unparseable/truncated.
    """
    path = PurePosixPath(relative_path)
    filename = path.name
    if not filename.endswith(".json"):
        return None

    stem_with_suffix = filename[:-5]
    if "__" not in stem_with_suffix:
        return None

    encoded_stem, suffix = stem_with_suffix.rsplit("__", 1)
    if len(suffix) != 16:
        return None

    try:
        decoded_id = urllib.parse.unquote(encoded_stem)
    except Exception:
        return None

    # Verify if decoded ID matches the suffix (rules out truncated stems)
    expected_hash = _compute_sha256_hex(decoded_id)
    if expected_hash[:16] == suffix:
        return decoded_id

    return None
