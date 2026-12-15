"""BEIR benchmark dataset conversion utilities for ClinSearch."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from clinsearch.data.models import AbstractSection, BiomedicalDocument
from clinsearch.data.models.supporting import (
    DocumentIdentifiers,
    Provenance,
    PublicationDate,
)
from clinsearch.evaluation.models import QrelItem, QrelsDataset


def convert_beir_corpus_to_documents(
    corpus: Mapping[str, Mapping[str, Any]],
    source: str = "scifact",
) -> list[BiomedicalDocument]:
    """Convert a BEIR corpus dictionary to canonical BiomedicalDocument records.

    Each BEIR corpus item contains:
        {"title": str, "text": str}

    Args:
        corpus: Mapping of document_id to document content dictionaries.
        source: Ingestion provenance source label.

    Returns:
        List of canonical BiomedicalDocument records ordered deterministically by document_id.
    """
    documents: list[BiomedicalDocument] = []
    for doc_id in sorted(corpus.keys(), key=str):
        item = corpus[doc_id]
        str_id = str(doc_id).strip()
        raw_title = str(item.get("title", "")).strip()
        title = raw_title if raw_title else "Untitled"
        raw_text = str(item.get("text", "")).strip()
        text = raw_text if raw_text else "No abstract content available."

        # Cap text so title + abstract does not exceed chunker max ceiling (10,000 chars)
        max_text_len = 9800 - len(title)
        if len(text) > max_text_len:
            text = text[:max_text_len].rstrip()

        doc = BiomedicalDocument(
            document_id=str_id,
            identifiers=DocumentIdentifiers(provider_id=str_id),
            title=title,
            abstract=(AbstractSection(label=None, text=text),),
            publication_date=PublicationDate(year=2020),
            provenance=Provenance(source=source, schema_version="1.0.0"),
        )
        documents.append(doc)

    return documents


def convert_beir_qrels_to_dataset(
    dataset_id: str,
    qrels: Mapping[str, Mapping[str, int | float]],
    version: str = "1.0.0",
) -> QrelsDataset:
    """Convert BEIR relevance judgments to a validated ClinSearch QrelsDataset.

    BEIR qrels format:
        {query_id: {doc_id: score}}

    Args:
        dataset_id: Benchmark dataset identifier (e.g. 'scifact').
        qrels: Mapping of query_id to target doc_ids and relevance scores.
        version: Dataset version string.

    Returns:
        Validated QrelsDataset with judgment_level='document'.
    """
    items: list[QrelItem] = []
    for qid in sorted(qrels.keys(), key=str):
        str_qid = str(qid).strip()
        targets = qrels[qid]
        for tid in sorted(targets.keys(), key=str):
            str_tid = str(tid).strip()
            score = int(targets[tid])
            items.append(
                QrelItem(
                    query_id=str_qid,
                    target_id=str_tid,
                    relevance=max(0, score),
                )
            )

    return QrelsDataset(
        dataset_id=dataset_id,
        version=version,
        judgment_level="document",
        qrels=tuple(items),
    )
