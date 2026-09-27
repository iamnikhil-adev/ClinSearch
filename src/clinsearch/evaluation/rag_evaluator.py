"""Evaluator orchestrating end-to-end RAG benchmark evaluation and reporting."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from clinsearch.evaluation.rag_metrics import (
    compute_abstention_accuracy,
    compute_citation_coverage,
    compute_citation_relevance,
    compute_citation_validity,
    compute_claim_support_precision,
    compute_lexical_overlap_heuristic,
)
from clinsearch.evaluation.rag_models import (
    RagEvalDataset,
    RagEvaluationReport,
    RagRun,
)


class RagEvaluator:
    """Evaluates RagRun responses against benchmark RagEvalDataset ground truth."""

    def evaluate_run(
        self,
        run: RagRun,
        dataset: RagEvalDataset,
    ) -> RagEvaluationReport:
        """Evaluate a RAG execution run against a benchmark dataset.

        Args:
            run: Executed RagRun containing per-query RagResponse envelopes.
            dataset: Curated ground-truth RagEvalDataset.

        Returns:
            RagEvaluationReport with aggregate and per-query evaluation scores.
        """
        items_by_qid = {item.query_id: item for item in dataset.items}
        per_query_metrics: dict[str, dict[str, float | None]] = {}
        abstention_pairs: list[tuple[bool, bool]] = []

        for resp in run.responses:
            qid = resp.query_id
            item = items_by_qid.get(qid)

            supplied_eids = {e.evidence_id for e in resp.evidence}
            evidence_chunk_map = {e.evidence_id: e.chunk_id for e in resp.evidence}
            evidence_doc_map = {e.evidence_id: e.document_id for e in resp.evidence}
            evidence_text_map = {e.evidence_id: e.text for e in resp.evidence}

            cited_docs = [
                evidence_doc_map[eid] for eid in resp.citations if eid in evidence_doc_map
            ]

            # Build claim-citation pairs
            claim_citation_pairs: list[tuple[str, str]] = []
            overlap_scores: list[float] = []

            for claim in resp.claims:
                for eid in claim.citations:
                    claim_citation_pairs.append((claim.text, eid))
                cited_texts = [
                    evidence_text_map[eid] for eid in claim.citations if eid in evidence_text_map
                ]
                score = compute_lexical_overlap_heuristic(claim.text, cited_texts)
                if score is not None:
                    overlap_scores.append(score)

            gold_chunks = (
                {
                    gj.claim_text.strip().lower(): set(gj.supporting_chunk_ids)
                    for gj in item.gold_claim_judgments
                }
                if item
                else {}
            )

            q_metrics: dict[str, float | None] = {
                "citation_validity": compute_citation_validity(resp.citations, supplied_eids),
                "citation_coverage": compute_citation_coverage(resp.claims),
                "citation_relevance": (
                    compute_citation_relevance(cited_docs, item.expected_document_ids)
                    if item
                    else None
                ),
                "claim_support_precision": compute_claim_support_precision(
                    claim_citation_pairs, gold_chunks, evidence_chunk_map
                ),
                "lexical_overlap_heuristic": (
                    float(sum(overlap_scores) / len(overlap_scores)) if overlap_scores else None
                ),
                "insufficient_evidence": 1.0 if resp.insufficient_evidence else 0.0,
            }

            if item is not None:
                abstention_pairs.append((item.should_abstain, resp.insufficient_evidence))

            per_query_metrics[qid] = q_metrics

        # Compute aggregate macro-averages over non-None values
        aggregate_metrics: dict[str, float | None] = {}
        if per_query_metrics:
            metric_keys = next(iter(per_query_metrics.values())).keys()
            for key in metric_keys:
                valid_vals: list[float] = []
                for qid in per_query_metrics:
                    v = per_query_metrics[qid][key]
                    if v is not None:
                        valid_vals.append(v)
                aggregate_metrics[key] = (
                    float(sum(valid_vals) / len(valid_vals)) if valid_vals else None
                )

        aggregate_metrics["abstention_accuracy"] = compute_abstention_accuracy(abstention_pairs)

        return RagEvaluationReport(
            report_id=f"rag_eval_{uuid.uuid4().hex[:12]}",
            run_id=run.run_id,
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            metrics=aggregate_metrics,
            per_query_metrics=per_query_metrics,
            provenance={
                "total_queries_evaluated": len(per_query_metrics),
                "benchmark_items_count": len(dataset.items),
            },
            created_at=datetime.now(UTC),
        )
