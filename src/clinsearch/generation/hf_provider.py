"""Hugging Face causal LM chat provider adapter for local generative inference."""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from clinsearch.generation.exceptions import InferenceError, ModelLoadError
from clinsearch.generation.models import GenerationConfig
from clinsearch.generation.protocols import (
    GenerationOutput,
    GenerationPrompt,
)

DEFAULT_QWEN_MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_QWEN_REVISION: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


class HuggingFaceChatGenerator:
    """Generation provider wrapping Hugging Face causal chat models (e.g. Qwen2.5)."""

    def __init__(
        self,
        model_id: str = DEFAULT_QWEN_MODEL_ID,
        model_revision: str = DEFAULT_QWEN_REVISION,
        device: str = "cpu",
        torch_dtype: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        self._model_id = model_id
        self._model_revision = model_revision
        self._device = device
        # bfloat16 halves memory on GPUs, but most CPUs lack native bfloat16 kernels and run it
        # several times slower than float32, so default to float32 on CPU.
        self._torch_dtype = torch_dtype or ("float32" if device == "cpu" else "bfloat16")
        self._tokenizer = tokenizer
        self._model = model
        self._initialized = tokenizer is not None and model is not None
        self._context_limit: int | None = None

        if (
            self._model is not None
            and hasattr(self._model, "config")
            and hasattr(self._model.config, "max_position_embeddings")
        ):
            self._context_limit = int(self._model.config.max_position_embeddings)

    def _ensure_initialized(self) -> None:
        """Lazily load model and tokenizer if not injected."""
        if self._initialized:
            return

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_id,
                revision=self._model_revision,
            )
            dtype = getattr(torch, self._torch_dtype, torch.float32)
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_id,
                revision=self._model_revision,
                dtype=dtype,
            )
            self._model.to(self._device)
            self._model.eval()

            if hasattr(self._model, "config") and hasattr(
                self._model.config, "max_position_embeddings"
            ):
                self._context_limit = int(self._model.config.max_position_embeddings)
            else:
                self._context_limit = 32768

            self._initialized = True
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load generative model '{self._model_id}' "
                f"at revision '{self._model_revision}': {exc}"
            ) from exc

    @property
    def provider_id(self) -> str:
        return "huggingface"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def context_limit(self) -> int:
        """Authoritative maximum context length derived from loaded model configuration."""
        if self._context_limit is None:
            self._ensure_initialized()
        assert self._context_limit is not None
        return self._context_limit

    @property
    def tokenizer(self) -> Any:
        self._ensure_initialized()
        return self._tokenizer

    def generate(
        self,
        prompt: GenerationPrompt,
        config: GenerationConfig,
    ) -> GenerationOutput:
        """Execute token generation consuming formatted_prompt without re-applying template."""
        self._ensure_initialized()

        start_time = time.perf_counter()
        try:
            # Tokenize formatted_prompt directly (NO second chat template application!)
            inputs = self._tokenizer(prompt.formatted_prompt, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            input_length = inputs["input_ids"].shape[1]

            generate_kwargs: dict[str, Any] = {
                "max_new_tokens": config.max_new_tokens,
                "repetition_penalty": config.repetition_penalty,
                "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
            }

            if config.temperature > 0.0:
                generate_kwargs["do_sample"] = True
                generate_kwargs["temperature"] = config.temperature
                generate_kwargs["top_p"] = config.top_p
            else:
                generate_kwargs["do_sample"] = False

            with torch.no_grad():
                output_tokens = self._model.generate(**inputs, **generate_kwargs)

            # Decode only newly generated tokens
            new_tokens = output_tokens[0][input_length:]
            raw_text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return GenerationOutput(
                raw_text=raw_text,
                prompt_tokens=input_length,
                completion_tokens=len(new_tokens),
                finish_reason="stop",
                latency_ms=latency_ms,
            )
        except Exception as exc:
            if isinstance(exc, InferenceError):
                raise
            raise InferenceError(f"Hugging Face generative inference failed: {exc}") from exc
