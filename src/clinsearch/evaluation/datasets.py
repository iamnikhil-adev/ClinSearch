"""Dataset serialization and loading utilities for evaluation qrels."""

from __future__ import annotations

import json
from pathlib import Path

from clinsearch.evaluation.models import QrelsDataset


def load_qrels_from_json(path: Path | str) -> QrelsDataset:
    """Load and validate a QrelsDataset from a JSON file.

    Expected JSON schema:
    {
        "dataset_id": "...",
        "version": "1.0.0",
        "judgment_level": "document" | "chunk",
        "qrels": [
            {"query_id": "...", "target_id": "...", "relevance": 1}
        ]
    }
    """
    file_path = Path(path)
    content = file_path.read_text(encoding="utf-8")
    data = json.loads(content)
    return QrelsDataset.model_validate(data)


def dump_qrels_to_json(dataset: QrelsDataset, path: Path | str) -> None:
    """Serialize a QrelsDataset to a JSON file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
