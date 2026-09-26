"""NCBI MedCPT Cross-Encoder implementation for candidate reranking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from clinsearch.reranking.exceptions import InferenceError, ModelLoadError
from clinsearch.reranking.models import RerankerConfig
from clinsearch.reranking.protocols import RerankerProtocol
from clinsearch.retrieval.models import FusedCandidate, RerankedCandidate


class MedCPTReranker:
    """Reranker wrapping ncbi/MedCPT-Cross-Encoder using raw scalar logits.

    The model scores sentence pairs (query_text, chunk_text) using a single-logit
    classification head. Higher scalar logit signifies higher biomedical relevance.
    Deterministic tie-breaking uses (rerank_score DESC, chunk_id ASC).
    """

    def __init__(
        self,
        config: RerankerConfig | None = None,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        self._config = config or RerankerConfig()
        self._tokenizer = tokenizer
        self._model = model
        self._initialized = tokenizer is not None and model is not None

    def _ensure_initialized(self) -> None:
        """Lazily load model and tokenizer if not injected."""
        if self._initialized:
            return

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._config.model_id,
                revision=self._config.model_revision,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self._config.model_id,
                revision=self._config.model_revision,
            )
            self._model.to(self._config.device)
            self._model.eval()
            self._initialized = True
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load cross-encoder '{self._config.model_id}' "
                f"at revision '{self._config.model_revision}': {exc}"
            ) from exc

    @property
    def model_id(self) -> str:
        return self._config.model_id

    @property
    def model_revision(self) -> str:
        return self._config.model_revision

    @property
    def config_fingerprint(self) -> str:
        return self._config.fingerprint

    def rerank(
        self,
        query_text: str,
        candidates: Sequence[FusedCandidate],
        chunk_texts: dict[str, str],
        top_k: int,
    ) -> tuple[RerankedCandidate, ...]:
        """Rerank candidates using raw cross-encoder scalar logits.

        Args:
            query_text: The search query text.
            candidates: Pre-filtered fused candidates to rerank.
            chunk_texts: Mapping of chunk_id -> chunk_text.
            top_k: Number of reranked candidates to return.

        Returns:
            Ordered tuple of RerankedCandidate with 1-based ranks.
        """
        if not candidates or top_k <= 0:
            return ()

        self._ensure_initialized()

        # Build query-chunk pairs
        pairs: list[list[str]] = []
        candidate_list: list[FusedCandidate] = []
        for c in candidates:
            text = chunk_texts.get(c.chunk_id)
            if text is None:
                raise InferenceError(f"Missing text for candidate chunk '{c.chunk_id}'.")
            pairs.append([query_text, text])
            candidate_list.append(c)

        batch_size = self._config.batch_size
        scores: list[float] = []

        try:
            with torch.no_grad():
                for i in range(0, len(pairs), batch_size):
                    batch_pairs = pairs[i : i + batch_size]
                    encoded = self._tokenizer(
                        batch_pairs,
                        truncation=True,
                        max_length=self._config.max_length,
                        padding=True,
                        return_tensors="pt",
                    )
                    encoded = {k: v.to(self._config.device) for k, v in encoded.items()}
                    outputs = self._model(**encoded)
                    # Raw scalar logits: shape (B,) or (B, 1)
                    logits = outputs.logits.squeeze(-1)
                    if logits.ndim == 0:
                        scores.append(float(logits.item()))
                    else:
                        for logit_val in logits.cpu().tolist():
                            scores.append(float(logit_val))
        except Exception as exc:
            if isinstance(exc, InferenceError):
                raise
            raise InferenceError(f"Cross-encoder inference failed: {exc}") from exc

        # Pair scores with candidate metadata
        scored: list[tuple[float, FusedCandidate]] = list(zip(scores, candidate_list, strict=True))

        # Deterministic sorting: raw logit score DESC, chunk_id ASC
        scored.sort(key=lambda x: (-x[0], x[1].chunk_id))
        truncated = scored[:top_k]

        return tuple(
            RerankedCandidate(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                rerank_score=score,
                rerank_rank=rank + 1,
                fusion_score=c.fusion_score,
                fusion_rank=c.fusion_rank,
                in_dense=c.in_dense,
                in_lexical=c.in_lexical,
                dense_score=c.dense_score,
                dense_rank=c.dense_rank,
                lexical_score=c.lexical_score,
                lexical_rank=c.lexical_rank,
            )
            for rank, (score, c) in enumerate(truncated)
        )


# Verify interface conformance at module load
_reranker_check: RerankerProtocol = MedCPTReranker(
    tokenizer=object(),
    model=object(),
)
