"""Evaluation orchestrator for retrieval runs against ground-truth qrels."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from clinsearch.evaluation.metrics import (
    compute_map_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from clinsearch.evaluation.models import EvaluationReport, QrelsDataset, RetrievalRun


class RetrievalEvaluator:
    """Evaluates RetrievalRun instances against QrelsDataset ground-truth relevance."""

    def __init__(self, k_values: Sequence[int] = (5, 10, 20)) -> None:
        self._k_values = tuple(k_values)

    def evaluate_run(
        self,
        run: RetrievalRun,
        qrels: QrelsDataset,
        projection_mode: Literal["chunk", "document"] = "document",
    ) -> EvaluationReport:
        """Evaluate a retrieval run against benchmark relevance judgments.

        Args:
            run: Container of per-query RetrievalResults.
            qrels: Ground-truth QrelsDataset.
            projection_mode:
                - 'document': Projects retrieved chunks to document_ids, deduplicating
                  by document_id while strictly preserving the rank of first occurrence.
                - 'chunk': Direct evaluation over ranked chunk_id sequence.

        Returns:
            EvaluationReport containing aggregate and per-query metric scores.
        """
        query_qrels = qrels.get_query_qrels()
        per_query_metrics: dict[str, dict[str, float]] = {}

        for result in run.results:
            qid = result.query_id
            qrels_for_q = query_qrels.get(qid, {})

            # Project retrieved targets according to projection_mode
            if projection_mode == "document":
                # Deduplicate document IDs preserving rank of first occurrence
                seen_docs: set[str] = set()
                ranked_targets: list[str] = []
                for c in result.candidates:
                    if c.document_id not in seen_docs:
                        seen_docs.add(c.document_id)
                        ranked_targets.append(c.document_id)
            else:
                ranked_targets = [c.chunk_id for c in result.candidates]

            # Compute metrics for this query
            q_metrics: dict[str, float] = {}
            for k in self._k_values:
                q_metrics[f"recall@{k}"] = compute_recall_at_k(ranked_targets, qrels_for_q, k)
                q_metrics[f"precision@{k}"] = compute_precision_at_k(ranked_targets, qrels_for_q, k)
                q_metrics[f"mrr@{k}"] = compute_mrr_at_k(ranked_targets, qrels_for_q, k)
                q_metrics[f"ndcg@{k}"] = compute_ndcg_at_k(ranked_targets, qrels_for_q, k)
                q_metrics[f"map@{k}"] = compute_map_at_k(ranked_targets, qrels_for_q, k)

            per_query_metrics[qid] = q_metrics

        # Compute macro-averaged aggregate metrics across all queries
        aggregate_metrics: dict[str, float] = {}
        num_queries = len(per_query_metrics)

        if num_queries > 0:
            all_metric_keys = next(iter(per_query_metrics.values())).keys()
            for key in all_metric_keys:
                total_val = sum(per_query_metrics[qid][key] for qid in per_query_metrics)
                aggregate_metrics[key] = float(total_val / num_queries)

        report_id = f"eval_{uuid.uuid4().hex[:12]}"
        return EvaluationReport(
            report_id=report_id,
            run_id=run.run_id,
            dataset_id=qrels.dataset_id,
            dataset_version=qrels.version,
            judgment_level=qrels.judgment_level,
            projection_mode=projection_mode,
            metrics=aggregate_metrics,
            per_query_metrics=per_query_metrics,
            provenance={
                "k_values": list(self._k_values),
                "total_queries_evaluated": num_queries,
            },
            created_at=datetime.now(UTC),
        )
