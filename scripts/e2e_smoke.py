"""End-to-end smoke test of every dashboard setting against real neural models.

Runs the FastAPI app in-process on the bundled demo index and exercises:
  * search with every top_k option offered by the dashboard,
  * ask in offline (extractive) mode with every top_k option,
  * ask in real (Qwen2.5-1.5B) mode for a supported and an unanswerable question.

Requires network access to the Hugging Face Hub (or a pre-populated HF cache).
Exits non-zero if any request fails or returns an unexpected shape.

Usage:
    uv run python scripts/e2e_smoke.py [--skip-real] [--real-top-k 3 5]
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

TOP_K_OPTIONS = (3, 5, 10, 15)
SEARCH_QUERIES = (
    ("Nirmatrelvir hospitalization high-risk outpatients", "35172054"),
    # Brand name: relies on retrieval.synonyms expanding Paxlovid to nirmatrelvir ritonavir
    ("Paxlovid hospitalization high-risk outpatients", "35172054"),
    ("Molnupiravir outpatient COVID-19 mortality", "36566761"),
    ("Remdesivir time to recovery hospitalized adults", "32445440"),
)
SUPPORTED_QUESTION = (
    "What was the observed efficacy of nirmatrelvir plus ritonavir in the EPIC-HR trial?"
)
UNANSWERABLE_QUESTION = "What is the recommended dose of insulin for type 1 diabetes in children?"


def _row(label: str, ok: bool, latency_s: float, detail: str) -> str:
    return f"| {label} | {'PASS' if ok else 'FAIL'} | {latency_s:.1f}s | {detail} |"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-real", action="store_true", help="Skip Qwen real-mode checks.")
    parser.add_argument("--real-top-k", type=int, nargs="+", default=[3, 5])
    args = parser.parse_args()

    workdir = Path(tempfile.mkdtemp(prefix="clinsearch-e2e-"))
    os.environ["CLINSEARCH_DATA_DIR"] = str(workdir)
    os.environ["CLINSEARCH_CORPUS_DIR"] = str(workdir / "corpus")
    os.environ["CLINSEARCH_INDEX_DIR"] = str(workdir / "indexes")
    os.environ.setdefault("CLINSEARCH_DEVICE", "cpu")

    from clinsearch.api.app import create_app
    from clinsearch.core.config import Settings
    from clinsearch.demo.seed import run_demo_seed

    settings = Settings()
    run_demo_seed(corpus_dir=settings.corpus_dir, index_dir=settings.index_dir)
    client = TestClient(create_app(settings=settings, generation_mode="mock"))

    rows: list[str] = []
    failures = 0

    def call(label: str, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        nonlocal failures
        start = time.perf_counter()
        response = client.post(path, json=payload)
        elapsed = time.perf_counter() - start
        body: dict[str, Any] = response.json()
        if response.status_code != 200:
            failures += 1
            rows.append(_row(label, False, elapsed, f"HTTP {response.status_code}: {body}"))
            return {}, elapsed
        return body, elapsed

    # 1. Search across every top_k option
    for query, expected_pmid in SEARCH_QUERIES:
        for top_k in TOP_K_OPTIONS:
            label = f"search k={top_k} '{query[:28]}'"
            body, elapsed = call(label, "/api/v1/search", {"query": query, "top_k": top_k})
            if not body:
                continue
            candidates = body["candidates"]
            passages = body.get("passages", {})
            top_doc = candidates[0]["document_id"] if candidates else "-"
            ok = (
                0 < len(candidates) <= top_k
                and all(passages.get(c["chunk_id"]) for c in candidates)
                and any(expected_pmid in c["document_id"] for c in candidates[:3])
            )
            failures += 0 if ok else 1
            rows.append(_row(label, ok, elapsed, f"{len(candidates)} hits, top={top_doc}"))

    # 2. Offline extractive ask across every top_k option
    for top_k in TOP_K_OPTIONS:
        for question, expect_answer in ((SUPPORTED_QUESTION, True), (UNANSWERABLE_QUESTION, None)):
            label = f"ask mock k={top_k} {'supported' if expect_answer else 'unanswerable'}"
            payload = {"question": question, "top_k": top_k, "mode": "mock"}
            body, elapsed = call(label, "/api/v1/ask", payload)
            if not body:
                continue
            ok = body["validation_provenance"]["is_valid"] or body["insufficient_evidence"]
            if expect_answer:
                ok = ok and not body["insufficient_evidence"]
            failures += 0 if ok else 1
            detail = f"abstain={body['insufficient_evidence']} answer={body['answer'][:90]!r}"
            rows.append(_row(label, ok, elapsed, detail))

    # 3. Real Qwen generation
    if not args.skip_real:
        for top_k in args.real_top_k:
            for question in (SUPPORTED_QUESTION, UNANSWERABLE_QUESTION):
                kind = "supported" if question == SUPPORTED_QUESTION else "unanswerable"
                label = f"ask real k={top_k} {kind}"
                payload = {"question": question, "top_k": top_k, "mode": "real"}
                body, elapsed = call(label, "/api/v1/ask", payload)
                if not body:
                    continue
                validation = body["validation_provenance"]
                ok = validation["is_valid"] or body["insufficient_evidence"]
                failures += 0 if ok else 1
                detail = (
                    f"abstain={body['insufficient_evidence']} "
                    f"type={body['abstention_type']} "
                    f"errors={list(validation['validation_errors'])} "
                    f"answer={body['answer'][:120]!r}"
                )
                rows.append(_row(label, ok, elapsed, detail))

    report = "\n".join(
        ["| Check | Result | Latency | Detail |", "| --- | --- | --- | --- |", *rows]
    )
    print(report)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("## ClinSearch end-to-end smoke test\n\n" + report + "\n")
    print(f"\n{failures} failing check(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
