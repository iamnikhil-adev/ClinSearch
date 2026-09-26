"""Retrieval evaluation metrics, benchmarks, and report generators."""

from clinsearch.evaluation.datasets import (
    dump_qrels_to_json,
    load_qrels_from_json,
)
from clinsearch.evaluation.evaluator import RetrievalEvaluator
from clinsearch.evaluation.exceptions import (
    EvaluationError,
    InvalidQrelsError,
    MetricComputationError,
)
from clinsearch.evaluation.metrics import (
    compute_map_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
)
from clinsearch.evaluation.models import (
    EvaluationReport,
    QrelItem,
    QrelsDataset,
    RetrievalRun,
)
from clinsearch.evaluation.reports import (
    format_evaluation_report,
    save_evaluation_report,
)

__all__ = [
    "EvaluationError",
    "EvaluationReport",
    "InvalidQrelsError",
    "MetricComputationError",
    "QrelItem",
    "QrelsDataset",
    "RetrievalEvaluator",
    "RetrievalRun",
    "compute_map_at_k",
    "compute_mrr_at_k",
    "compute_ndcg_at_k",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "dump_qrels_to_json",
    "format_evaluation_report",
    "load_qrels_from_json",
    "save_evaluation_report",
]
