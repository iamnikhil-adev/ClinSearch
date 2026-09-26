"""MedCPT embedding adapter implementation using Hugging Face Transformers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from clinsearch.data.chunking.models import DocumentChunk
from clinsearch.data.embeddings.exceptions import (
    DimensionMismatchError,
    InferenceError,
    ModelLoadError,
    TokenizerError,
)
from clinsearch.data.embeddings.models import EmbeddingBatch, EmbeddingConfig, QueryEmbedding


class MedCPTEmbedder:
    """NCBI MedCPT embedding adapter for biomedical documents and queries.

    Encapsulates separate Hugging Face models:
    - Article Encoder: ncbi/MedCPT-Article-Encoder
    - Query Encoder: ncbi/MedCPT-Query-Encoder
    """

    def __init__(
        self,
        doc_tokenizer: Any | None = None,
        doc_model: Any | None = None,
        query_tokenizer: Any | None = None,
        query_model: Any | None = None,
    ) -> None:
        """Initialize MedCPTEmbedder with optional pre-injected tokenizers and models.

        Pre-injection enables deterministic, offline unit testing without network downloads.
        """
        self._doc_tokenizer = doc_tokenizer
        self._doc_model = doc_model
        self._query_tokenizer = query_tokenizer
        self._query_model = query_model

    def _get_device(self, config: EmbeddingConfig) -> torch.device:
        if config.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(config.device)

    def _get_dtype(self, config: EmbeddingConfig) -> torch.dtype:
        if config.dtype == "float16":
            return torch.float16
        if config.dtype == "bfloat16":
            return torch.bfloat16
        return torch.float32

    def _load_document_encoder(self, config: EmbeddingConfig) -> tuple[Any, Any]:
        if self._doc_tokenizer is not None and self._doc_model is not None:
            return self._doc_tokenizer, self._doc_model

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                config.document_model_id,
                revision=config.document_model_revision,
            )
            model = AutoModel.from_pretrained(
                config.document_model_id,
                revision=config.document_model_revision,
                torch_dtype=self._get_dtype(config),
            )
            model.to(self._get_device(config))
            model.eval()
            self._doc_tokenizer = tokenizer
            self._doc_model = model
            return tokenizer, model
        except Exception as e:
            raise ModelLoadError(
                f"Failed to load document encoder '{config.document_model_id}' "
                f"(revision '{config.document_model_revision}'): {e}"
            ) from e

    def _load_query_encoder(self, config: EmbeddingConfig) -> tuple[Any, Any]:
        if self._query_tokenizer is not None and self._query_model is not None:
            return self._query_tokenizer, self._query_model

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                config.query_model_id,
                revision=config.query_model_revision,
            )
            model = AutoModel.from_pretrained(
                config.query_model_id,
                revision=config.query_model_revision,
                torch_dtype=self._get_dtype(config),
            )
            model.to(self._get_device(config))
            model.eval()
            self._query_tokenizer = tokenizer
            self._query_model = model
            return tokenizer, model
        except Exception as e:
            raise ModelLoadError(
                f"Failed to load query encoder '{config.query_model_id}' "
                f"(revision '{config.query_model_revision}'): {e}"
            ) from e

    def embed_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        config: EmbeddingConfig,
    ) -> EmbeddingBatch:
        """Encode a sequence of document chunks using MedCPT Article Encoder."""
        if not chunks:
            return EmbeddingBatch(
                chunk_ids=(),
                vectors=np.empty((0, 768), dtype=np.float32),
                dimension=768,
                model_id=config.document_model_id,
                model_revision=config.document_model_revision,
                config_fingerprint=config.fingerprint,
                normalized=config.normalize_embeddings,
                batch_size=config.batch_size,
                device=config.device,
            )

        tokenizer, model = self._load_document_encoder(config)
        device = self._get_device(config)
        chunk_ids = tuple(c.chunk_id for c in chunks)
        texts = [c.text for c in chunks]

        vectors_list: list[np.ndarray] = []
        batch_size = config.batch_size

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            try:
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=config.max_input_tokens,
                    return_tensors="pt",
                )
            except Exception as e:
                raise TokenizerError(f"Tokenization failed on document chunks batch: {e}") from e

            encoded = {k: v.to(device) for k, v in encoded.items()}

            try:
                with torch.no_grad():
                    outputs = model(**encoded)
                    if config.pooling_strategy == "cls":
                        embeds = outputs[0][:, 0]
                    else:
                        mask = encoded["attention_mask"].unsqueeze(-1)
                        embeds = (outputs[0] * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

                    if config.normalize_embeddings:
                        embeds = torch.nn.functional.normalize(embeds, p=2, dim=1)

                    batch_vecs = embeds.detach().cpu().to(torch.float32).numpy()
                    vectors_list.append(batch_vecs)
            except Exception as e:
                raise InferenceError(f"Inference failed on document encoder: {e}") from e

        all_vectors = (
            np.concatenate(vectors_list, axis=0)
            if vectors_list
            else np.empty((0, 768), dtype=np.float32)
        )

        if all_vectors.shape[1] != 768:
            raise DimensionMismatchError(
                f"Expected embedding dimension 768, got {all_vectors.shape[1]}."
            )

        return EmbeddingBatch(
            chunk_ids=chunk_ids,
            vectors=all_vectors,
            dimension=all_vectors.shape[1],
            model_id=config.document_model_id,
            model_revision=config.document_model_revision,
            config_fingerprint=config.fingerprint,
            normalized=config.normalize_embeddings,
            batch_size=config.batch_size,
            device=str(device),
        )

    def embed_query(
        self,
        query: str,
        config: EmbeddingConfig,
    ) -> QueryEmbedding:
        """Encode a search query using MedCPT Query Encoder."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query string cannot be empty or whitespace-only.")

        tokenizer, model = self._load_query_encoder(config)
        device = self._get_device(config)

        try:
            encoded = tokenizer(
                [clean_query],
                padding=True,
                truncation=True,
                max_length=config.max_input_tokens,
                return_tensors="pt",
            )
        except Exception as e:
            raise TokenizerError(f"Tokenization failed on query: {e}") from e

        encoded = {k: v.to(device) for k, v in encoded.items()}

        try:
            with torch.no_grad():
                outputs = model(**encoded)
                if config.pooling_strategy == "cls":
                    embeds = outputs[0][:, 0]
                else:
                    mask = encoded["attention_mask"].unsqueeze(-1)
                    embeds = (outputs[0] * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

                if config.normalize_embeddings:
                    embeds = torch.nn.functional.normalize(embeds, p=2, dim=1)

                query_vec = embeds.detach().cpu().to(torch.float32).numpy()[0]
        except Exception as e:
            raise InferenceError(f"Inference failed on query encoder: {e}") from e

        if query_vec.shape[0] != 768:
            raise DimensionMismatchError(
                f"Expected query embedding dimension 768, got {query_vec.shape[0]}."
            )

        return QueryEmbedding(
            query_text=clean_query,
            vector=query_vec,
            dimension=query_vec.shape[0],
            model_id=config.query_model_id,
            model_revision=config.query_model_revision,
            config_fingerprint=config.fingerprint,
            normalized=config.normalize_embeddings,
            device=str(device),
        )
