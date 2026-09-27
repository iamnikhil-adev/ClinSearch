"""Orchestration pipeline for evidence-grounded RAG generation and validation."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Literal

from clinsearch.data.embeddings.models import QueryEmbedding
from clinsearch.data.indexing.dense import FaissDenseIndex
from clinsearch.data.indexing.lexical import BM25LexicalIndex
from clinsearch.data.indexing.models import IndexManifest
from clinsearch.generation.citation import CitationValidator
from clinsearch.generation.evidence import EvidencePacker
from clinsearch.generation.exceptions import CitationValidationError, MalformedOutputError
from clinsearch.generation.models import (
    GenerationConfig,
    GenerationProvenance,
    RagResponse,
    RetrievalProvenance,
    StageLatencies,
    ValidationProvenance,
)
from clinsearch.generation.parser import AnswerParser
from clinsearch.generation.prompt import PromptBuilder
from clinsearch.generation.protocols import GenerationPrompt, GenerationProviderProtocol
from clinsearch.retrieval.pipeline import RetrievalPipeline
from clinsearch.retrieval.protocols import ChunkResolverProtocol

DEFAULT_ABSTENTION_TEXT = (
    "Based on the provided biomedical literature excerpts, there is insufficient "
    "evidence to answer this question safely."
)


class RagPipeline:
    """Orchestrates end-to-end evidence-grounded RAG question answering."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        chunk_resolver: ChunkResolverProtocol,
        provider: GenerationProviderProtocol,
        config: GenerationConfig | None = None,
    ) -> None:
        self._retrieval_pipeline = retrieval_pipeline
        self._chunk_resolver = chunk_resolver
        self._provider = provider
        self._config = config or GenerationConfig()

    @property
    def config(self) -> GenerationConfig:
        return self._config

    @property
    def provider(self) -> GenerationProviderProtocol:
        return self._provider

    def generate_answer(
        self,
        query_id: str,
        query: QueryEmbedding,
        dense_index: FaissDenseIndex,
        lexical_index: BM25LexicalIndex,
        manifest: IndexManifest,
        top_k: int | None = None,
    ) -> RagResponse:
        """Execute end-to-end evidence retrieval, generation, and citation validation.

        Args:
            query_id: Benchmark or request query identifier.
            query: Authoritative QueryEmbedding instance.
            dense_index: FAISS dense index.
            lexical_index: BM25 lexical index.
            manifest: Index manifest containing embedding fingerprint provenance.
            top_k: Candidate retrieval limit override.

        Returns:
            RagResponse containing answer, attributed claims, evidence, and typed provenance.
        """
        start_total = time.perf_counter()
        retrieval_ms = 0.0
        packing_ms = 0.0
        prompt_ms = 0.0
        gen_ms = 0.0
        val_ms = 0.0

        # -------------------------------------------------------------
        # Stage 1: Candidate Retrieval via M3
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        retrieval_result = self._retrieval_pipeline.retrieve(
            query_id=query_id,
            query=query,
            dense_index=dense_index,
            lexical_index=lexical_index,
            manifest=manifest,
            top_k=top_k,
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        retrieval_cfg_fp = None
        if hasattr(self._retrieval_pipeline, "config") and hasattr(
            self._retrieval_pipeline.config, "fingerprint"
        ):
            candidate_fp = self._retrieval_pipeline.config.fingerprint
            if isinstance(candidate_fp, str):
                retrieval_cfg_fp = candidate_fp

        retrieval_prov = RetrievalProvenance(
            index_id=manifest.index_id,
            query_fingerprint=query.config_fingerprint,
            retrieval_config_fingerprint=retrieval_cfg_fp,
            reranker_model_id=retrieval_result.reranker_model_id,
            reranker_model_revision=retrieval_result.reranker_model_revision,
            reranker_config_fingerprint=retrieval_result.reranker_config_fingerprint,
            candidates_retrieved=len(retrieval_result.candidates),
        )

        # -------------------------------------------------------------
        # Stage 2: Deterministic Pre-Generation Abstention Check
        # -------------------------------------------------------------
        candidates = retrieval_result.candidates
        abstain_deterministic = False

        if not candidates:
            abstain_deterministic = True
        else:
            top_cand = candidates[0]
            # Check stage-specific threshold
            if (
                retrieval_result.reranker_model_id is not None
                and self._config.min_reranker_score is not None
            ):
                score = getattr(top_cand, "rerank_score", None)
                if score is not None and score < self._config.min_reranker_score:
                    abstain_deterministic = True
            elif self._config.min_fusion_score is not None:
                score = getattr(top_cand, "fusion_score", None)
                if score is not None and score < self._config.min_fusion_score:
                    abstain_deterministic = True

        if abstain_deterministic:
            total_ms = (time.perf_counter() - start_total) * 1000.0
            latencies = StageLatencies(
                retrieval_latency_ms=retrieval_ms,
                total_latency_ms=total_ms,
            )
            return self._build_abstention_response(
                query_id=query_id,
                question=query.query_text,
                abstention_type="deterministic_pre_generation",
                retrieval_prov=retrieval_prov,
                latencies=latencies,
            )

        # -------------------------------------------------------------
        # Stage 3: Evidence Selection & Packaging
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        evidence = EvidencePacker.pack(
            candidates=candidates,
            resolver=self._chunk_resolver,
            config=self._config,
            index_id=manifest.index_id,
        )
        packing_ms = (time.perf_counter() - t0) * 1000.0

        if not evidence:
            total_ms = (time.perf_counter() - start_total) * 1000.0
            latencies = StageLatencies(
                retrieval_latency_ms=retrieval_ms,
                evidence_packing_latency_ms=packing_ms,
                total_latency_ms=total_ms,
            )
            return self._build_abstention_response(
                query_id=query_id,
                question=query.query_text,
                abstention_type="deterministic_pre_generation",
                retrieval_prov=retrieval_prov,
                latencies=latencies,
            )

        # -------------------------------------------------------------
        # Stage 4: Prompt Construction & Token Accounting
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        prompt = PromptBuilder.build(
            question=query.query_text,
            evidence=evidence,
            config=self._config,
            tokenizer=self._provider.tokenizer,
            context_limit=self._provider.context_limit,
        )
        prompt_ms = (time.perf_counter() - t0) * 1000.0

        # -------------------------------------------------------------
        # Stage 5: Generation Execution
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        output = self._provider.generate(prompt, self._config)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        generation_prov = GenerationProvenance(
            provider=self._provider.provider_id,
            model_id=self._provider.model_id,
            model_revision=self._provider.model_revision,
            template_version=self._config.template_version,
            generation_config_fingerprint=self._config.fingerprint,
            prompt_tokens=output.prompt_tokens,
            completion_tokens=output.completion_tokens,
        )

        # -------------------------------------------------------------
        # Stage 6: Structured Parsing with Orchestrated Bounded Repair (1x)
        # -------------------------------------------------------------
        parsed_answer = None
        try:
            parsed_answer = AnswerParser.parse(output.raw_text)
        except MalformedOutputError as parse_err:
            # Single bounded repair attempt owned by RagPipeline
            repair_user_prompt = (
                f"{prompt.user_prompt}\n\n"
                f"PREVIOUS ATTEMPT FAILED STRICT SCHEMA VALIDATION:\n{parse_err}\n"
                "You must fix the formatting error and re-emit strictly valid JSON adhering "
                "to the schema."
            )
            repair_formatted = PromptBuilder._format_chat_template(
                prompt.system_prompt, repair_user_prompt, self._provider.tokenizer
            )
            repair_prompt = GenerationPrompt(
                system_prompt=prompt.system_prompt,
                user_prompt=repair_user_prompt,
                formatted_prompt=repair_formatted,
                template_version=prompt.template_version,
                prompt_fingerprint=prompt.prompt_fingerprint,
            )
            t_repair = time.perf_counter()
            repair_output = self._provider.generate(repair_prompt, self._config)
            gen_ms += (time.perf_counter() - t_repair) * 1000.0
            # Strict parse second time; raises MalformedOutputError if still invalid
            parsed_answer = AnswerParser.parse(repair_output.raw_text)

        # -------------------------------------------------------------
        # Stage 7: Deterministic Citation Validation
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        validation_res = CitationValidator.validate(parsed_answer, evidence)
        val_ms = (time.perf_counter() - t0) * 1000.0

        validation_prov = ValidationProvenance(
            is_valid=validation_res.is_valid,
            valid_citations=validation_res.valid_citations,
            invalid_citations=validation_res.invalid_citations,
            uncited_claims=validation_res.uncited_claims,
            validation_errors=validation_res.validation_errors,
        )

        if not validation_res.is_valid and not parsed_answer.insufficient_evidence:
            raise CitationValidationError(
                f"Generated response failed citation validation: {validation_res.validation_errors}"
            )

        # -------------------------------------------------------------
        # Stage 8: Application-Level Answer Rendering
        # -------------------------------------------------------------
        abstention_type: Literal["none", "deterministic_pre_generation", "model_declared"]
        if parsed_answer.insufficient_evidence:
            final_answer = parsed_answer.answer_text
            abstention_type = "model_declared"
        else:
            # Render human-facing answer from validated structured claims
            if parsed_answer.claims:
                claim_texts: list[str] = []
                for c in parsed_answer.claims:
                    if c.citations:
                        claim_texts.append(f"{c.text} [{', '.join(c.citations)}]")
                    else:
                        claim_texts.append(c.text)
                final_answer = " ".join(claim_texts)
            else:
                final_answer = parsed_answer.answer_text
            abstention_type = "none"

        total_ms = (time.perf_counter() - start_total) * 1000.0
        latencies = StageLatencies(
            retrieval_latency_ms=retrieval_ms,
            evidence_packing_latency_ms=packing_ms,
            prompt_building_latency_ms=prompt_ms,
            generation_latency_ms=gen_ms,
            validation_latency_ms=val_ms,
            total_latency_ms=total_ms,
        )

        return RagResponse(
            query_id=query_id,
            question=query.query_text,
            answer=final_answer,
            claims=parsed_answer.claims,
            citations=parsed_answer.citations_used,
            evidence=evidence,
            insufficient_evidence=parsed_answer.insufficient_evidence,
            abstention_type=abstention_type,
            retrieval_provenance=retrieval_prov,
            generation_provenance=generation_prov,
            validation_provenance=validation_prov,
            stage_latencies_ms=latencies,
            created_at=datetime.now(UTC),
        )

    def _build_abstention_response(
        self,
        query_id: str,
        question: str,
        abstention_type: Literal["none", "deterministic_pre_generation", "model_declared"],
        retrieval_prov: RetrievalProvenance,
        latencies: StageLatencies,
    ) -> RagResponse:
        """Construct a standardized abstention response envelope."""
        gen_prov = GenerationProvenance(
            provider=self._provider.provider_id,
            model_id=self._provider.model_id,
            model_revision=self._provider.model_revision,
            template_version=self._config.template_version,
            generation_config_fingerprint=self._config.fingerprint,
            prompt_tokens=0,
            completion_tokens=0,
        )
        val_prov = ValidationProvenance(
            is_valid=True,
            valid_citations=(),
            invalid_citations=(),
            uncited_claims=(),
            validation_errors=(),
        )
        return RagResponse(
            query_id=query_id,
            question=question,
            answer=DEFAULT_ABSTENTION_TEXT,
            claims=(),
            citations=(),
            evidence=(),
            insufficient_evidence=True,
            abstention_type=abstention_type,
            retrieval_provenance=retrieval_prov,
            generation_provenance=gen_prov,
            validation_provenance=val_prov,
            stage_latencies_ms=latencies,
            created_at=datetime.now(UTC),
        )
