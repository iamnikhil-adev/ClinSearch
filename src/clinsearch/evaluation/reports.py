"""Evaluation report formatting and serialization utilities."""

from __future__ import annotations

from pathlib import Path

from clinsearch.evaluation.models import EvaluationReport


def format_evaluation_report(report: EvaluationReport) -> str:
    """Format an EvaluationReport into a human-readable summary table."""
    lines: list[str] = [
        f"Evaluation Report: {report.report_id}",
        f"Run ID:            {report.run_id}",
        f"Dataset:           {report.dataset_id} (v{report.dataset_version})",
        f"Judgment Level:    {report.judgment_level}",
        f"Projection Mode:   {report.projection_mode}",
        "-" * 50,
        f"{'Metric':<25} {'Score':>15}",
        "-" * 50,
    ]

    for metric_name, score in sorted(report.metrics.items()):
        lines.append(f"{metric_name:<25} {score:>15.4f}")

    lines.append("-" * 50)
    lines.append(f"Total Queries Evaluated: {len(report.per_query_metrics)}")
    return "\n".join(lines)


def save_evaluation_report(report: EvaluationReport, path: Path | str) -> None:
    """Serialize an EvaluationReport to disk in JSON format."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
