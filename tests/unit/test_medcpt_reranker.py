"""Unit tests for MedCPTReranker."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from clinsearch.reranking.exceptions import InferenceError, ModelLoadError
from clinsearch.reranking.medcpt_reranker import MedCPTReranker
from clinsearch.reranking.models import RerankerConfig
from clinsearch.reranking.protocols import RerankerProtocol
from clinsearch.retrieval.models import FusedCandidate


def _make_fused_candidate(
    chunk_id: str,
    document_id: str = "doc_1",
    fusion_score: float = 0.5,
    fusion_rank: int = 1,
) -> FusedCandidate:
    return FusedCandidate(
        chunk_id=chunk_id,
        document_id=document_id,
        fusion_score=fusion_score,
        fusion_rank=fusion_rank,
        in_dense=True,
        in_lexical=True,
        dense_score=0.8,
        dense_rank=1,
        lexical_score=10.0,
        lexical_rank=1,
    )


class MockModelOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


def test_protocol_conformance() -> None:
    reranker = MedCPTReranker(
        config=RerankerConfig(),
        tokenizer=MagicMock(),
        model=MagicMock(),
    )
    assert isinstance(reranker, RerankerProtocol)
    assert reranker.model_id == "ncbi/MedCPT-Cross-Encoder"
    assert reranker.model_revision == "71caf65d4927987813984f54c284405a13fcca49"
    assert len(reranker.config_fingerprint) == 16


def test_empty_candidates_or_top_k_zero() -> None:
    reranker = MedCPTReranker(config=RerankerConfig(), tokenizer=MagicMock(), model=MagicMock())
    assert reranker.rerank("query", (), {}, top_k=5) == ()

    cand = _make_fused_candidate("c1")
    assert reranker.rerank("query", (cand,), {"c1": "text"}, top_k=0) == ()
    assert reranker.rerank("query", (cand,), {"c1": "text"}, top_k=-1) == ()


def test_rerank_batching_and_ordering() -> None:
    config = RerankerConfig(batch_size=2)
    mock_tokenizer = MagicMock()
    mock_model = MagicMock()

    # Suppose we have 3 candidates
    candidates = (
        _make_fused_candidate("c1", document_id="doc1", fusion_score=0.9, fusion_rank=1),
        _make_fused_candidate("c2", document_id="doc2", fusion_score=0.8, fusion_rank=2),
        _make_fused_candidate("c3", document_id="doc3", fusion_score=0.7, fusion_rank=3),
    )
    chunk_texts = {
        "c1": "aspirin dosage",
        "c2": "ibuprofen dosage",
        "c3": "paracetamol dosage",
    }

    # Batch 1 (2 items): logits [2.5, 5.0]
    # Batch 2 (1 item): logits [3.0]
    mock_tokenizer.side_effect = [
        {
            "input_ids": torch.tensor([[1, 2], [3, 4]]),
            "attention_mask": torch.tensor([[1, 1], [1, 1]]),
        },
        {"input_ids": torch.tensor([[5, 6]]), "attention_mask": torch.tensor([[1, 1]])},
    ]

    mock_model.side_effect = [
        MockModelOutput(logits=torch.tensor([2.5, 5.0])),
        MockModelOutput(logits=torch.tensor([3.0])),
    ]

    reranker = MedCPTReranker(config=config, tokenizer=mock_tokenizer, model=mock_model)
    results = reranker.rerank(
        query_text="pain relief",
        candidates=candidates,
        chunk_texts=chunk_texts,
        top_k=2,
    )

    assert len(results) == 2
    # c2 had logit 5.0 -> rank 1
    assert results[0].chunk_id == "c2"
    assert results[0].document_id == "doc2"
    assert results[0].rerank_rank == 1
    assert pytest.approx(results[0].rerank_score) == 5.0
    assert results[0].fusion_rank == 2

    # c3 had logit 3.0 -> rank 2
    assert results[1].chunk_id == "c3"
    assert results[1].document_id == "doc3"
    assert results[1].rerank_rank == 2
    assert pytest.approx(results[1].rerank_score) == 3.0

    # Ensure tokenizer received query-chunk pairs
    assert mock_tokenizer.call_count == 2
    assert mock_model.call_count == 2


def test_rerank_deterministic_tie_breaking() -> None:
    config = RerankerConfig(batch_size=4)
    mock_tokenizer = MagicMock()
    mock_model = MagicMock()

    candidates = (
        _make_fused_candidate("chunk_z"),
        _make_fused_candidate("chunk_a"),
    )
    chunk_texts = {
        "chunk_z": "text z",
        "chunk_a": "text a",
    }

    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[1, 2], [3, 4]]),
        "attention_mask": torch.tensor([[1, 1], [1, 1]]),
    }
    # Identical raw logits
    mock_model.return_value = MockModelOutput(logits=torch.tensor([4.0, 4.0]))

    reranker = MedCPTReranker(config=config, tokenizer=mock_tokenizer, model=mock_model)
    results = reranker.rerank("query", candidates, chunk_texts, top_k=2)

    assert len(results) == 2
    # chunk_a must come before chunk_z due to chunk_id ASC tie breaking
    assert results[0].chunk_id == "chunk_a"
    assert results[1].chunk_id == "chunk_z"


def test_rerank_missing_chunk_text() -> None:
    reranker = MedCPTReranker(
        config=RerankerConfig(),
        tokenizer=MagicMock(),
        model=MagicMock(),
    )
    candidates = (_make_fused_candidate("c1"),)
    with pytest.raises(InferenceError, match="Missing text for candidate chunk 'c1'"):
        reranker.rerank("query", candidates, {}, top_k=1)


def test_rerank_inference_failure() -> None:
    mock_tokenizer = MagicMock(side_effect=RuntimeError("Tokenization crash"))
    mock_model = MagicMock()

    reranker = MedCPTReranker(
        config=RerankerConfig(),
        tokenizer=mock_tokenizer,
        model=mock_model,
    )
    candidates = (_make_fused_candidate("c1"),)
    with pytest.raises(InferenceError, match="Cross-encoder inference failed"):
        reranker.rerank("query", candidates, {"c1": "text"}, top_k=1)


def test_lazy_initialization_failure() -> None:
    reranker = MedCPTReranker(config=RerankerConfig())
    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            side_effect=RuntimeError("Huggingface unavailable"),
        ),
        pytest.raises(ModelLoadError, match="Failed to load cross-encoder"),
    ):
        reranker.rerank("query", (_make_fused_candidate("c1"),), {"c1": "text"}, top_k=1)


def test_lazy_initialization_success() -> None:
    mock_tok = MagicMock()
    mock_tok.return_value = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.tensor([[1, 1]]),
    }
    mock_mod = MagicMock()
    mock_mod.return_value = MockModelOutput(logits=torch.tensor([1.23]))

    reranker = MedCPTReranker(config=RerankerConfig())
    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok) as mock_tok_cls,
        patch(
            "transformers.AutoModelForSequenceClassification.from_pretrained",
            return_value=mock_mod,
        ) as mock_mod_cls,
    ):
        results = reranker.rerank(
            "query",
            (_make_fused_candidate("c1"),),
            {"c1": "text"},
            top_k=1,
        )
        assert mock_tok_cls.called
        assert mock_mod_cls.called
        assert len(results) == 1
        assert pytest.approx(results[0].rerank_score) == 1.23
