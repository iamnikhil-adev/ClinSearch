"""Retrieval and generation evaluation metrics, benchmarks, and report generators."""

from clinsearch.evaluation.beir import (
    convert_beir_corpus_to_documents,
    convert_beir_qrels_to_dataset,
)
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
from clinsearch.evaluation.rag_evaluator import RagEvaluator
from clinsearch.evaluation.rag_metrics import (
    compute_abstention_accuracy,
    compute_citation_coverage,
    compute_citation_relevance,
    compute_citation_validity,
    compute_claim_support_precision,
    compute_lexical_overlap_heuristic,
)
from clinsearch.evaluation.rag_models import (
    ClaimGroundingJudgment,
    RagEvalDataset,
    RagEvalItem,
    RagEvaluationReport,
    RagRun,
)
from clinsearch.evaluation.reports import (
    format_evaluation_report,
    save_evaluation_report,
)

__all__ = [
    "ClaimGroundingJudgment",
    "EvaluationError",
    "EvaluationReport",
    "InvalidQrelsError",
    "MetricComputationError",
    "QrelItem",
    "QrelsDataset",
    "RagEvalDataset",
    "RagEvalItem",
    "RagEvaluationReport",
    "RagEvaluator",
    "RagRun",
    "RetrievalEvaluator",
    "RetrievalRun",
    "compute_abstention_accuracy",
    "compute_citation_coverage",
    "compute_citation_relevance",
    "compute_citation_validity",
    "compute_claim_support_precision",
    "compute_lexical_overlap_heuristic",
    "compute_map_at_k",
    "compute_mrr_at_k",
    "compute_ndcg_at_k",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "convert_beir_corpus_to_documents",
    "convert_beir_qrels_to_dataset",
    "dump_qrels_to_json",
    "format_evaluation_report",
    "load_qrels_from_json",
    "save_evaluation_report",
]
