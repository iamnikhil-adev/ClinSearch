"""Evidence packaging, budgeting, and diversity enforcement for generation context."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from clinsearch.generation.models import EvidenceItem, GenerationConfig
from clinsearch.retrieval.models import FusedCandidate, RerankedCandidate
from clinsearch.retrieval.protocols import ChunkResolverProtocol


class EvidencePacker:
    """Selects, budgets, and packages retrieved candidates into an ordered evidence tuple."""

    @staticmethod
    def pack(
        candidates: Sequence[FusedCandidate | RerankedCandidate],
        resolver: ChunkResolverProtocol,
        config: GenerationConfig,
        index_id: str,
    ) -> tuple[EvidenceItem, ...]:
        """Pack candidates into generation-local EvidenceItems respecting budgets.

        Args:
            candidates: Ranked candidate sequence from M3 retrieval.
            resolver: Protocol for resolving opaque chunk_ids to document_id and text.
            config: Generation configuration governing limits and diversity.
            index_id: Provenance identifier of the active index.

        Returns:
            Tuple of EvidenceItem instances labeled E1, E2, ... in rank order.
        """
        if not candidates or config.max_evidence_items <= 0:
            return ()

        # Resolve all chunk records in one batch
        candidate_chunk_ids = [c.chunk_id for c in candidates]
        resolved = resolver.resolve(candidate_chunk_ids)

        packed: list[EvidenceItem] = []
        doc_chunk_counts: dict[str, int] = {}
        accumulated_token_est = 0

        for cand in candidates:
            if len(packed) >= config.max_evidence_items:
                break

            record = resolved[cand.chunk_id]
            doc_id = record.document_id

            # Enforce per-document diversity limit
            current_doc_count = doc_chunk_counts.get(doc_id, 0)
            if current_doc_count >= config.max_chunks_per_document:
                continue

            # Preliminary heuristic token budget filter ((len + 2) // 4)
            chunk_token_est = max(1, (len(record.text) + 2) // 4)
            if packed and (accumulated_token_est + chunk_token_est > config.max_evidence_tokens):
                # Cannot fit within preliminary budget
                continue

            doc_chunk_counts[doc_id] = current_doc_count + 1
            accumulated_token_est += chunk_token_est

            evidence_id = f"E{len(packed) + 1}"
            if isinstance(cand, RerankedCandidate):
                score = cand.rerank_score
                rank = cand.rerank_rank
                stage: Literal["reranked", "fused"] = "reranked"
            else:
                score = cand.fusion_score
                rank = cand.fusion_rank
                stage = "fused"

            item = EvidenceItem(
                evidence_id=evidence_id,
                chunk_id=cand.chunk_id,
                document_id=doc_id,
                text=record.text,
                retrieval_rank=rank,
                retrieval_score=score,
                source_stage=stage,
                index_id=index_id,
            )
            packed.append(item)

        return tuple(packed)
