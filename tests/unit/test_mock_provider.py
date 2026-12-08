"""Unit tests for MockGenerationProvider and provider protocol conformance."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from clinsearch.generation.hf_provider import (
    DEFAULT_QWEN_MODEL_ID,
    DEFAULT_QWEN_REVISION,
    HuggingFaceChatGenerator,
)
from clinsearch.generation.mock_provider import MockGenerationProvider
from clinsearch.generation.models import GenerationConfig
from clinsearch.generation.protocols import GenerationPrompt, GenerationProviderProtocol


def test_mock_provider_conformance() -> None:
    provider = MockGenerationProvider()
    assert isinstance(provider, GenerationProviderProtocol)
    assert provider.provider_id == "mock"
    assert provider.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert provider.model_revision == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert provider.context_limit == 32768
    assert provider.tokenizer is not None


def test_mock_provider_generation() -> None:
    custom_resp = (
        '{"answer_text": "Custom", "claims": [], '
        '"citations_used": [], "insufficient_evidence": true}'
    )
    provider = MockGenerationProvider(responses=[custom_resp])
    config = GenerationConfig()
    prompt = GenerationPrompt(
        system_prompt="sys",
        user_prompt="usr",
        formatted_prompt="<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nusr<|im_end|>\n",
        template_version="v1.0.0",
        prompt_fingerprint="fp12345678901234",
    )

    out = provider.generate(prompt, config)
    assert out.raw_text == custom_resp
    assert out.prompt_tokens > 0
    assert out.completion_tokens > 0
    assert out.latency_ms >= 0.0
    assert provider.call_count == 1


def test_hf_provider_pass_through_formatted_prompt() -> None:
    """Verify HuggingFaceChatGenerator tokenizes formatted_prompt without re-applying template."""
    mock_tok = MagicMock()
    mock_tok.pad_token_id = 0
    mock_tok.eos_token_id = 1
    mock_tok.return_value = {"input_ids": MagicMock(shape=[1, 10])}
    mock_tok.decode.return_value = "Generated text"

    mock_model = MagicMock()
    mock_model.config.max_position_embeddings = 32768
    mock_model.generate.return_value = [[0] * 15]

    generator = HuggingFaceChatGenerator(
        tokenizer=mock_tok,
        model=mock_model,
    )
    assert isinstance(generator, GenerationProviderProtocol)
    assert generator.context_limit == 32768

    prompt = GenerationPrompt(
        system_prompt="sys",
        user_prompt="usr",
        formatted_prompt="ALREADY_FORMATTED_PROMPT_STRING",
        template_version="v1.0.0",
        prompt_fingerprint="fp1",
    )
    out = generator.generate(prompt, GenerationConfig())

    assert out.raw_text == "Generated text"
    # Ensure tokenizer was called with formatted_prompt directly
    mock_tok.assert_called_with("ALREADY_FORMATTED_PROMPT_STRING", return_tensors="pt")
    # Verify apply_chat_template was NEVER called by the generator
    assert not mock_tok.apply_chat_template.called


def test_hf_provider_lazy_loading_passes_approved_revision() -> None:
    """Prove HuggingFaceChatGenerator passes approved immutable revision to from_pretrained."""
    mock_tok = MagicMock()
    mock_model = MagicMock()
    mock_model.config.max_position_embeddings = 32768

    generator = HuggingFaceChatGenerator(
        model_id=DEFAULT_QWEN_MODEL_ID,
        model_revision=DEFAULT_QWEN_REVISION,
    )
    assert not generator._initialized

    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok) as mock_tok_cls,
        patch(
            "transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model
        ) as mock_mod_cls,
    ):
        # Accessing context_limit lazily triggers initialization
        limit = generator.context_limit
        assert limit == 32768
        assert generator._initialized

        # Verify from_pretrained was called with approved immutable revision
        mock_tok_cls.assert_called_once_with(
            "Qwen/Qwen2.5-1.5B-Instruct",
            revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        )
        mock_mod_cls.assert_called_once()
        assert mock_mod_cls.call_args[0][0] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert mock_mod_cls.call_args[1]["revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def test_hf_provider_context_limit_derived_from_model_config() -> None:
    """Verify context_limit is authoritative from loaded model config, not a static hardcode."""
    mock_model_32k = MagicMock()
    mock_model_32k.config.max_position_embeddings = 32768
    gen_32k = HuggingFaceChatGenerator(tokenizer=MagicMock(), model=mock_model_32k)
    assert gen_32k.context_limit == 32768

    # Verify a different model config resolves dynamically to that config's limit
    mock_model_16k = MagicMock()
    mock_model_16k.config.max_position_embeddings = 16384
    gen_16k = HuggingFaceChatGenerator(tokenizer=MagicMock(), model=mock_model_16k)
    assert gen_16k.context_limit == 16384


def _extractive_prompt(question: str) -> GenerationPrompt:
    user_prompt = "\n".join(
        [
            "<literature_evidence>",
            '  <item id="E1" doc_id="111">',
            "    Statins improve long-term outcomes in atherosclerotic disease. Short.",
            "  </item>",
            '  <item id="E2" doc_id="222">',
            "    Background text here. Nirmatrelvir plus ritonavir lowered the risk of "
            "hospitalization by 89% compared with placebo.",
            "  </item>",
            "</literature_evidence>",
            "",
            "<user_question>",
            f"  {question}",
            "</user_question>",
        ]
    )
    return GenerationPrompt(
        system_prompt="sys",
        user_prompt=user_prompt,
        formatted_prompt=user_prompt,
        template_version="v1.0.0",
        prompt_fingerprint="fp12345678901234",
    )


def test_extractive_provider_answers_from_matching_evidence() -> None:
    import json

    from clinsearch.generation.mock_provider import ExtractiveMockProvider

    provider = ExtractiveMockProvider()
    assert isinstance(provider, GenerationProviderProtocol)
    assert provider.provider_id == "mock-extractive"

    output = provider.generate(
        _extractive_prompt("Did nirmatrelvir reduce hospitalization?"), GenerationConfig()
    )
    payload = json.loads(output.raw_text)
    assert payload["insufficient_evidence"] is False
    assert payload["citations_used"] == ["E2"]
    assert payload["claims"][0]["citations"] == ["E2"]
    assert "89%" in payload["answer_text"]
    assert "Background text" not in payload["answer_text"]


def test_extractive_provider_abstains_without_overlap() -> None:
    import json

    from clinsearch.generation.mock_provider import ExtractiveMockProvider

    provider = ExtractiveMockProvider()
    output = provider.generate(
        _extractive_prompt("What is the capital of France?"), GenerationConfig()
    )
    payload = json.loads(output.raw_text)
    assert payload["insufficient_evidence"] is True
    assert payload["claims"] == []
    assert payload["citations_used"] == []


def test_extractive_provider_is_fresh_per_call() -> None:
    import json

    from clinsearch.generation.mock_provider import ExtractiveMockProvider

    provider = ExtractiveMockProvider()
    first = json.loads(
        provider.generate(_extractive_prompt("statins outcomes"), GenerationConfig()).raw_text
    )
    second = json.loads(
        provider.generate(
            _extractive_prompt("nirmatrelvir hospitalization"), GenerationConfig()
        ).raw_text
    )
    assert first["citations_used"] == ["E1"]
    assert second["citations_used"] == ["E2"]
