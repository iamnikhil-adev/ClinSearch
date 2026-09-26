"""Unit tests for MedCPTEmbedder adapter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from clinsearch.data.chunking.models import ChunkMetadata, DocumentChunk, SourceSpan
from clinsearch.data.embeddings.exceptions import (
    DimensionMismatchError,
    InferenceError,
    ModelLoadError,
    TokenizerError,
)
from clinsearch.data.embeddings.medcpt import MedCPTEmbedder
from clinsearch.data.embeddings.models import EmbeddingConfig


def _make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc_test",
        chunk_index=0,
        text=text,
        metadata=ChunkMetadata(
            source_spans=(
                SourceSpan(
                    source_type="abstract",
                    section_index=0,
                    start_char=0,
                    end_char=len(text),
                ),
            ),
            section_labels=("BACKGROUND",),
            is_title_chunk=False,
        ),
        character_count=len(text),
        word_count=len(text.split()),
        estimated_token_count=max(1, (len(text) + 2) // 4),
        chunker_version="v1.0.0_abcdef1234567890",
    )


class MockModelOutput:
    """Mock huggingface model output containing last_hidden_state as first element."""

    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx == 0:
            return self.last_hidden_state
        raise IndexError(idx)


def _create_mock_tokenizer_and_model(
    hidden_dim: int = 768,
    fail_tokenizer: bool = False,
    fail_model: bool = False,
) -> tuple[MagicMock, MagicMock]:
    tokenizer = MagicMock()
    model = MagicMock()

    if fail_tokenizer:
        tokenizer.side_effect = RuntimeError("Tokenizer failed to encode text")
        return tokenizer, model

    def tokenizer_side_effect(batch_texts: list[str], **_kwargs: object) -> dict[str, torch.Tensor]:
        batch_size = len(batch_texts)
        seq_len = 10
        input_ids = torch.ones((batch_size, seq_len), dtype=torch.long)
        attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    tokenizer.side_effect = tokenizer_side_effect

    if fail_model:
        model.side_effect = RuntimeError("Forward pass failed")
        return tokenizer, model

    def model_side_effect(**inputs: torch.Tensor) -> MockModelOutput:
        batch_size = inputs["input_ids"].shape[0]
        seq_len = inputs["input_ids"].shape[1]
        # Return deterministic tensor
        t = torch.ones((batch_size, seq_len, hidden_dim), dtype=torch.float32)
        return MockModelOutput(t)

    model.side_effect = model_side_effect
    return tokenizer, model


def test_embed_chunks_empty() -> None:
    embedder = MedCPTEmbedder()
    config = EmbeddingConfig()

    batch = embedder.embed_chunks([], config=config)

    assert len(batch) == 0
    assert batch.vectors.shape == (0, 768)
    assert batch.chunk_ids == ()


def test_embed_chunks_cls_pooling_and_normalization() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(hidden_dim=768)
    embedder = MedCPTEmbedder(doc_tokenizer=mock_tok, doc_model=mock_mod)
    config = EmbeddingConfig(
        pooling_strategy="cls",
        normalize_embeddings=True,
        batch_size=2,
    )

    chunks = [
        _make_chunk("c1", "Text one"),
        _make_chunk("c2", "Text two"),
        _make_chunk("c3", "Text three"),
    ]

    batch = embedder.embed_chunks(chunks, config=config)

    assert len(batch) == 3
    assert batch.dimension == 768
    assert batch.vectors.shape == (3, 768)
    assert batch.normalized is True

    # Check L2 unit norm for every row
    norms = np.linalg.norm(batch.vectors, axis=1)
    np.testing.assert_allclose(norms, [1.0, 1.0, 1.0], atol=1e-5)

    # 3 chunks with batch_size=2 requires 2 tokenizer & model calls
    assert mock_tok.call_count == 2
    assert mock_mod.call_count == 2


def test_embed_chunks_mean_pooling_unnormalized() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(hidden_dim=768)
    embedder = MedCPTEmbedder(doc_tokenizer=mock_tok, doc_model=mock_mod)
    config = EmbeddingConfig(
        pooling_strategy="mean",
        normalize_embeddings=False,
        batch_size=10,
    )

    chunks = [_make_chunk("c1", "Text one"), _make_chunk("c2", "Text two")]
    batch = embedder.embed_chunks(chunks, config=config)

    assert len(batch) == 2
    assert batch.normalized is False
    norms = np.linalg.norm(batch.vectors, axis=1)
    # Since mock outputs ones, unnormalized norm is sqrt(768) ~ 27.7128
    np.testing.assert_allclose(norms, [np.sqrt(768), np.sqrt(768)], atol=1e-3)


def test_embed_chunks_dimension_mismatch() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(hidden_dim=512)
    embedder = MedCPTEmbedder(doc_tokenizer=mock_tok, doc_model=mock_mod)
    config = EmbeddingConfig()

    chunks = [_make_chunk("c1", "Text one")]

    with pytest.raises(DimensionMismatchError, match="Expected embedding dimension 768, got 512"):
        embedder.embed_chunks(chunks, config=config)


def test_embed_chunks_tokenizer_error() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(fail_tokenizer=True)
    embedder = MedCPTEmbedder(doc_tokenizer=mock_tok, doc_model=mock_mod)
    config = EmbeddingConfig()

    chunks = [_make_chunk("c1", "Text one")]

    with pytest.raises(TokenizerError, match="Tokenization failed on document chunks batch"):
        embedder.embed_chunks(chunks, config=config)


def test_embed_chunks_inference_error() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(fail_model=True)
    embedder = MedCPTEmbedder(doc_tokenizer=mock_tok, doc_model=mock_mod)
    config = EmbeddingConfig()

    chunks = [_make_chunk("c1", "Text one")]

    with pytest.raises(InferenceError, match="Inference failed on document encoder"):
        embedder.embed_chunks(chunks, config=config)


def test_embed_query_success() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(hidden_dim=768)
    embedder = MedCPTEmbedder(query_tokenizer=mock_tok, query_model=mock_mod)
    config = EmbeddingConfig(normalize_embeddings=True)

    result = embedder.embed_query("hypertension clinical trial", config=config)

    assert result.query_text == "hypertension clinical trial"
    assert result.dimension == 768
    assert result.vector.shape == (768,)
    assert result.normalized is True
    np.testing.assert_allclose(np.linalg.norm(result.vector), 1.0, atol=1e-5)


@pytest.mark.parametrize("invalid_query", ["", "   ", "\n\t"])
def test_embed_query_rejects_empty(invalid_query: str) -> None:
    embedder = MedCPTEmbedder()
    config = EmbeddingConfig()

    with pytest.raises(ValueError, match="cannot be empty or whitespace-only"):
        embedder.embed_query(invalid_query, config=config)


def test_embed_query_tokenizer_error() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(fail_tokenizer=True)
    embedder = MedCPTEmbedder(query_tokenizer=mock_tok, query_model=mock_mod)
    config = EmbeddingConfig()

    with pytest.raises(TokenizerError, match="Tokenization failed on query"):
        embedder.embed_query("hypertension", config=config)


def test_embed_query_inference_error() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(fail_model=True)
    embedder = MedCPTEmbedder(query_tokenizer=mock_tok, query_model=mock_mod)
    config = EmbeddingConfig()

    with pytest.raises(InferenceError, match="Inference failed on query encoder"):
        embedder.embed_query("hypertension", config=config)


def test_embed_query_dimension_mismatch() -> None:
    mock_tok, mock_mod = _create_mock_tokenizer_and_model(hidden_dim=384)
    embedder = MedCPTEmbedder(query_tokenizer=mock_tok, query_model=mock_mod)
    config = EmbeddingConfig()

    with pytest.raises(
        DimensionMismatchError, match="Expected query embedding dimension 768, got 384"
    ):
        embedder.embed_query("hypertension", config=config)


def test_model_load_error_on_document_encoder() -> None:
    embedder = MedCPTEmbedder()
    config = EmbeddingConfig()

    with (
        patch(
            "clinsearch.data.embeddings.medcpt.AutoTokenizer.from_pretrained",
            side_effect=RuntimeError("Network unreachable"),
        ),
        pytest.raises(ModelLoadError, match="Failed to load document encoder"),
    ):
        embedder.embed_chunks([_make_chunk("c1", "text")], config=config)


def test_model_load_error_on_query_encoder() -> None:
    embedder = MedCPTEmbedder()
    config = EmbeddingConfig()

    with (
        patch(
            "clinsearch.data.embeddings.medcpt.AutoTokenizer.from_pretrained",
            side_effect=RuntimeError("Disk full"),
        ),
        pytest.raises(ModelLoadError, match="Failed to load query encoder"),
    ):
        embedder.embed_query("sample query", config=config)


def test_device_and_dtype_helpers() -> None:
    embedder = MedCPTEmbedder()

    # Device
    assert embedder._get_device(EmbeddingConfig(device="cpu")) == torch.device("cpu")
    # Dtype
    assert embedder._get_dtype(EmbeddingConfig(dtype="float32")) == torch.float32
    assert embedder._get_dtype(EmbeddingConfig(dtype="float16")) == torch.float16
    assert embedder._get_dtype(EmbeddingConfig(dtype="bfloat16")) == torch.bfloat16
