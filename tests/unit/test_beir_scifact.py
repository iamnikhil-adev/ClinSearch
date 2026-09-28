"""Unit tests for BEIR dataset conversion utilities."""

from __future__ import annotations

from clinsearch.evaluation.beir import (
    convert_beir_corpus_to_documents,
    convert_beir_qrels_to_dataset,
)


def test_convert_beir_corpus_to_documents() -> None:
    corpus = {
        "doc_2": {
            "title": "Second Study",
            "text": "Detailed findings on biomarker expressions.",
        },
        "doc_1": {
            "title": "First Study",
            "text": "Introductory trial results.",
        },
        "doc_empty": {
            "title": "",
            "text": "",
        },
    }

    docs = convert_beir_corpus_to_documents(corpus, source="scifact")

    # Sorted order by doc_id
    assert len(docs) == 3
    assert docs[0].document_id == "doc_1"
    assert docs[0].title == "First Study"
    assert docs[0].abstract[0].text == "Introductory trial results."
    assert docs[0].identifiers.provider_id == "doc_1"
    assert docs[0].provenance.source == "scifact"

    assert docs[1].document_id == "doc_2"
    assert docs[1].title == "Second Study"

    # Fallbacks for empty title/text
    assert docs[2].document_id == "doc_empty"
    assert docs[2].title == "Untitled"
    assert docs[2].abstract[0].text == "No abstract content available."


def test_convert_beir_qrels_to_dataset() -> None:
    qrels = {
        "q2": {
            "doc_b": 1,
            "doc_c": 2,
        },
        "q1": {
            "doc_a": 1,
            "doc_negative": -1,  # Should clamp to 0
        },
    }

    dataset = convert_beir_qrels_to_dataset(
        dataset_id="scifact_test",
        qrels=qrels,
        version="2.0.0",
    )

    assert dataset.dataset_id == "scifact_test"
    assert dataset.version == "2.0.0"
    assert dataset.judgment_level == "document"
    assert len(dataset.qrels) == 4

    # Queries sorted
    assert dataset.qrels[0].query_id == "q1"
    assert dataset.qrels[0].target_id == "doc_a"
    assert dataset.qrels[0].relevance == 1

    assert dataset.qrels[1].query_id == "q1"
    assert dataset.qrels[1].target_id == "doc_negative"
    assert dataset.qrels[1].relevance == 0

    assert dataset.qrels[2].query_id == "q2"
    assert dataset.qrels[2].target_id == "doc_b"

    assert dataset.qrels[3].query_id == "q2"
    assert dataset.qrels[3].target_id == "doc_c"
    assert dataset.qrels[3].relevance == 2


def test_convert_beir_qrels_duplicate_validation() -> None:
    # If qrels mapping has unique keys, convert_beir_qrels_to_dataset always succeeds
    qrels = {
        "q1": {"doc_1": 1},
    }
    dataset = convert_beir_qrels_to_dataset(dataset_id="test", qrels=qrels)
    assert len(dataset.qrels) == 1
