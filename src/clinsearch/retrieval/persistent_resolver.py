"""Persistent file-backed chunk resolver implementation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from clinsearch.retrieval.exceptions import ChunkResolutionError
from clinsearch.retrieval.protocols import ChunkRecord, ChunkResolverProtocol


class PersistentChunkResolver:
    """Persistent, file-backed chunk resolver implementing ChunkResolverProtocol.

    Operates on verified chunk data pre-validated by IndexRepository.
    """

    def __init__(self, records: dict[str, ChunkRecord]) -> None:
        self._records = dict(records)

    @classmethod
    def from_records(cls, records: Sequence[ChunkRecord]) -> PersistentChunkResolver:
        """Construct resolver from an iterable sequence of ChunkRecord instances.

        Parameters
        ----------
        records : Sequence[ChunkRecord]
            Pre-verified chunk records.

        Returns
        -------
        PersistentChunkResolver
            Initialized resolver with O(1) in-memory lookup.

        Raises
        ------
        ValueError
            If duplicate chunk IDs are present in the input sequence.
        """
        lookup: dict[str, ChunkRecord] = {}
        for rec in records:
            if rec.chunk_id in lookup:
                raise ValueError(
                    f"Duplicate chunk_id detected while loading resolver: '{rec.chunk_id}'"
                )
            lookup[rec.chunk_id] = rec
        return cls(lookup)

    @classmethod
    def from_chunks_file(cls, chunks_path: Path | str) -> PersistentChunkResolver:
        """Construct resolver from an explicitly verified chunks.jsonl file.

        Parameters
        ----------
        chunks_path : Path | str
            Filesystem path to a verified chunks.jsonl artifact.

        Returns
        -------
        PersistentChunkResolver
            Initialized resolver.

        Raises
        ------
        ValueError
            If duplicate chunk IDs are encountered or records are malformed.
        FileNotFoundError
            If chunks_path does not exist.
        """
        path = Path(chunks_path)
        if not path.is_file():
            raise FileNotFoundError(f"Chunks file not found at: {path}")

        lookup: dict[str, ChunkRecord] = {}
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                    chunk_id = str(data["chunk_id"])
                    doc_id = str(data["document_id"])
                    text = str(data["text"])
                except Exception as exc:
                    raise ValueError(
                        f"Malformed chunk record at line {line_no} in {path}: {exc}"
                    ) from exc

                if chunk_id in lookup:
                    raise ValueError(
                        f"Duplicate chunk_id '{chunk_id}' encountered at line {line_no} in {path}"
                    )
                lookup[chunk_id] = ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    text=text,
                )

        return cls(lookup)

    def resolve(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        """Resolve a sequence of opaque chunk IDs to ChunkRecord instances.

        Parameters
        ----------
        chunk_ids : Sequence[str]
            Sequence of chunk IDs to resolve.

        Returns
        -------
        dict[str, ChunkRecord]
            Dictionary mapping each requested chunk_id to its ChunkRecord.

        Raises
        ------
        ChunkResolutionError
            If any chunk_id cannot be resolved.
        """
        resolved: dict[str, ChunkRecord] = {}
        missing: list[str] = []

        for cid in chunk_ids:
            rec = self._records.get(cid)
            if rec is None:
                missing.append(cid)
            else:
                resolved[cid] = rec

        if missing:
            raise ChunkResolutionError(
                f"Failed to resolve {len(missing)} chunk(s): {missing[:5]}"
                + ("..." if len(missing) > 5 else "")
            )

        return resolved

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, chunk_id: str) -> bool:
        return chunk_id in self._records


# Verify interface conformance at module load
_resolver_check: ChunkResolverProtocol = PersistentChunkResolver({})
