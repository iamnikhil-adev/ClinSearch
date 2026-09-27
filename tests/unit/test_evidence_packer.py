"""Unit tests for EvidencePacker context selection, budgeting, and diversity."""

from __future__ import annotations

import pytest

from clinsearch.generation.evidence import EvidencePacker
from clinsearch.generation.models import GenerationConfig
from clinsearch.retrieval.models import FusedCandidate, RerankedCandidate
from clinsearch.retrieval.protocols import ChunkRecord
from clinsearch.retrieval.resolver import InMemoryChunkResolver


def _make_candidate(
    chunk_id: str,
    rank: int = 1,
    score: float = 0.9,
    reranked: bool = False,
) -> FusedCandidate | RerankedCandidate:
    if reranked:
        return RerankedCandidate(
            chunk_id=chunk_id,
            document_id=f"doc_{chunk_id}",
            rerank_score=score,
            rerank_rank=rank,
            fusion_score=score,
            fusion_rank=rank,
            in_dense=True,
            in_lexical=True,
        )
    return FusedCandidate(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        fusion_score=score,
        fusion_rank=rank,
        in_dense=True,
        in_lexical=True,
    )


def test_empty_candidates() -> None:
    resolver = InMemoryChunkResolver()
    config = GenerationConfig(max_evidence_items=5)
    assert EvidencePacker.pack((), resolver, config, "idx1") == ()


def test_evidence_packing_and_id_assignment() -> None:
    records = {
        "c1": ChunkRecord(chunk_id="c1", document_id="docA", text="Text 1"),
        "c2": ChunkRecord(chunk_id="c2", document_id="docB", text="Text 2"),
    }
    resolver = InMemoryChunkResolver(records)
    candidates = (
        _make_candidate("c1", rank=1, score=4.5, reranked=True),
        _make_candidate("c2", rank=2, score=2.1, reranked=True),
    )
    config = GenerationConfig(max_evidence_items=5)

    evidence = EvidencePacker.pack(candidates, resolver, config, "idx1")
    assert len(evidence) == 2
    assert evidence[0].evidence_id == "E1"
    assert evidence[0].chunk_id == "c1"
    assert evidence[0].document_id == "docA"
    assert evidence[0].text == "Text 1"
    assert evidence[0].retrieval_rank == 1
    assert pytest.approx(evidence[0].retrieval_score) == 4.5
    assert evidence[0].source_stage == "reranked"
    assert evidence[0].index_id == "idx1"

    assert evidence[1].evidence_id == "E2"
    assert evidence[1].chunk_id == "c2"
    assert evidence[1].document_id == "docB"
    assert evidence[1].retrieval_rank == 2


def test_diversity_limit_per_document() -> None:
    # 3 chunks from docA, max_chunks_per_document = 2
    records = {
        "c1": ChunkRecord(chunk_id="c1", document_id="docA", text="Chunk A1"),
        "c2": ChunkRecord(chunk_id="c2", document_id="docA", text="Chunk A2"),
        "c3": ChunkRecord(chunk_id="c3", document_id="docA", text="Chunk A3"),
        "c4": ChunkRecord(chunk_id="c4", document_id="docB", text="Chunk B1"),
    }
    resolver = InMemoryChunkResolver(records)
    candidates = (
        _make_candidate("c1", rank=1),
        _make_candidate("c2", rank=2),
        _make_candidate("c3", rank=3),
        _make_candidate("c4", rank=4),
    )
    config = GenerationConfig(max_evidence_items=5, max_chunks_per_document=2)

    evidence = EvidencePacker.pack(candidates, resolver, config, "idx1")
    assert len(evidence) == 3
    # c3 should be skipped due to docA reaching limit of 2
    assert [e.chunk_id for e in evidence] == ["c1", "c2", "c4"]
    assert [e.evidence_id for e in evidence] == ["E1", "E2", "E3"]


def test_max_evidence_tokens_budget() -> None:
    # Text length 500 chars -> token est approx 125
    records = {
        "c1": ChunkRecord(chunk_id="c1", document_id="docA", text="A" * 500),
        "c2": ChunkRecord(chunk_id="c2", document_id="docB", text="B" * 500),
        "c3": ChunkRecord(chunk_id="c3", document_id="docC", text="C" * 500),
    }
    resolver = InMemoryChunkResolver(records)
    candidates = (
        _make_candidate("c1", rank=1),
        _make_candidate("c2", rank=2),
        _make_candidate("c3", rank=3),
    )
    # Budget of 300 tokens -> fits c1 (125) and c2 (125) = 250, c3 (total 375) exceeds 300
    config = GenerationConfig(max_evidence_tokens=300, max_evidence_items=5)

    evidence = EvidencePacker.pack(candidates, resolver, config, "idx1")
    assert len(evidence) == 2
    assert [e.chunk_id for e in evidence] == ["c1", "c2"]
