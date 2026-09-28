"""Command-line interface entry point for ClinSearch."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import uuid
from pathlib import Path

from clinsearch import __version__
from clinsearch.core.config import get_settings


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""
    settings = get_settings()

    parser = argparse.ArgumentParser(
        prog="clinsearch",
        description="ClinSearch: Biomedical Information Retrieval & Research Platform.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: version
    subparsers.add_parser("version", help="Show application version.")

    # Command: info
    subparsers.add_parser("info", help="Show application and environment runtime information.")

    # Command: config-check
    subparsers.add_parser("config-check", help="Validate and inspect active configuration.")

    # Command: ingest (legacy M1 raw PubMed ingestion)
    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest raw PubMed literature XML by search query or target PMIDs."
    )
    source_group = ingest_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--query",
        type=str,
        help="NCBI search query string (e.g. 'machine learning radiology').",
    )
    source_group.add_argument(
        "--pmids",
        type=str,
        help="Comma-separated list of target PMIDs (e.g. '42796321,42796287').",
    )
    ingest_parser.add_argument(
        "--max-results",
        type=int,
        default=100,
        help="Maximum PMIDs to retrieve when querying (default: 100).",
    )
    ingest_parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Chunk size for EFetch batch retrieval (default: 200).",
    )
    ingest_parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw/pubmed",
        help="Target directory for raw XML archival (default: data/raw/pubmed).",
    )
    ingest_parser.add_argument(
        "--no-save-raw",
        action="store_true",
        help="Disable raw XML persistence.",
    )
    ingest_parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Fail fast and abort immediately on batch retrieval failure.",
    )
    ingest_parser.add_argument(
        "--manifest-out",
        type=str,
        default=None,
        help="Optional path to write the metadata-only JSON audit manifest.",
    )

    # Command: corpus ingest (M5 DocumentCorpus ingestion)
    corpus_parser = subparsers.add_parser(
        "corpus", help="Manage canonical biomedical document corpus."
    )
    corpus_subparsers = corpus_parser.add_subparsers(
        dest="corpus_action", help="Corpus subcommands"
    )
    corpus_ingest = corpus_subparsers.add_parser(
        "ingest", help="Ingest PubMed literature directly into DocumentCorpus."
    )
    c_source = corpus_ingest.add_mutually_exclusive_group(required=True)
    c_source.add_argument(
        "--query",
        type=str,
        help="NCBI search query string.",
    )
    c_source.add_argument(
        "--pmids",
        type=str,
        help="Comma-separated target PMIDs.",
    )
    corpus_ingest.add_argument(
        "--max-results",
        type=int,
        default=100,
        help="Maximum PMIDs to retrieve when querying (default: 100).",
    )
    corpus_ingest.add_argument(
        "--corpus-dir",
        type=str,
        default=str(settings.corpus_dir),
        help=f"Target corpus directory (default: {settings.corpus_dir}).",
    )
    corpus_ingest.add_argument(
        "--snapshot-id",
        type=str,
        default=None,
        help="Optional snapshot identifier to create after ingestion.",
    )

    # Command: index build
    index_parser = subparsers.add_parser("index", help="Build and manage search indexes.")
    index_subparsers = index_parser.add_subparsers(dest="index_action", help="Index subcommands")
    index_build = index_subparsers.add_parser(
        "build", help="Build a snapshot-bound persistent search index."
    )
    index_build.add_argument(
        "--corpus-dir",
        type=str,
        default=str(settings.corpus_dir),
        help=f"Corpus directory containing the snapshot (default: {settings.corpus_dir}).",
    )
    index_build.add_argument(
        "--snapshot-id",
        type=str,
        required=True,
        help="Authoritative corpus snapshot identifier (REQUIRED).",
    )
    index_build.add_argument(
        "--index-dir",
        type=str,
        default=str(settings.index_dir),
        help=f"Output directory for persistent indexes (default: {settings.index_dir}).",
    )
    index_build.add_argument(
        "--index-id",
        type=str,
        default=None,
        help="Explicit index identity (defaults to deterministic snapshot-derived ID).",
    )
    index_build.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation (default: 32).",
    )

    # Command: search
    search_parser = subparsers.add_parser(
        "search", help="Execute multi-stage hybrid search with cross-encoder reranking."
    )
    search_parser.add_argument(
        "query",
        type=str,
        help="Biomedical search query text.",
    )
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top candidates to retrieve (default: 10).",
    )
    search_parser.add_argument(
        "--index-id",
        type=str,
        default=settings.default_index_id,
        help=f"Search index identifier (default: {settings.default_index_id}).",
    )
    search_parser.add_argument(
        "--index-dir",
        type=str,
        default=str(settings.index_dir),
        help=f"Indexes base directory (default: {settings.index_dir}).",
    )
    search_parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON results.",
    )

    # Command: ask
    ask_parser = subparsers.add_parser(
        "ask", help="Evidence-grounded biomedical RAG question answering."
    )
    ask_parser.add_argument(
        "question",
        type=str,
        help="Biomedical question text.",
    )
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of evidence chunks to retrieve (default: 5).",
    )
    ask_parser.add_argument(
        "--mode",
        type=str,
        choices=["real", "mock"],
        default=None,
        help=f"Generation mode (default: {settings.generation_mode}).",
    )
    ask_parser.add_argument(
        "--index-id",
        type=str,
        default=settings.default_index_id,
        help=f"Search index identifier (default: {settings.default_index_id}).",
    )
    ask_parser.add_argument(
        "--index-dir",
        type=str,
        default=str(settings.index_dir),
        help=f"Indexes base directory (default: {settings.index_dir}).",
    )
    ask_parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON response.",
    )

    # Command: eval
    eval_parser = subparsers.add_parser(
        "eval", help="Evaluate retrieval or RAG performance against benchmark datasets."
    )
    eval_parser.add_argument(
        "--mode",
        type=str,
        choices=["rag", "retrieval", "beir"],
        default="rag",
        help="Evaluation mode (default: rag).",
    )
    eval_parser.add_argument(
        "--dataset",
        type=str,
        default="scifact",
        help="Target BEIR dataset identifier (default: scifact).",
    )
    eval_parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run smoke test on 20 queries first (beir mode).",
    )
    eval_parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Path to evaluation benchmark dataset JSON file.",
    )
    eval_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k evaluation cutoff (default: 5 for rag, 10 for retrieval).",
    )
    eval_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write evaluation report JSON.",
    )
    eval_parser.add_argument(
        "--json",
        action="store_true",
        help="Output evaluation report as raw JSON to stdout.",
    )

    # Command: serve
    serve_parser = subparsers.add_parser(
        "serve", help="Launch FastAPI REST API server and interactive literature dashboard."
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default=settings.server_host,
        help=f"Bind host address (default: {settings.server_host}).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=settings.server_port,
        help=f"Bind port (default: {settings.server_port}).",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload on code change.",
    )
    serve_parser.add_argument(
        "--mode",
        type=str,
        choices=["real", "mock"],
        default=None,
        help=f"Default generation mode (default: {settings.generation_mode}).",
    )
    serve_parser.add_argument(
        "--index-id",
        type=str,
        default=settings.default_index_id,
        help=f"Search index identifier (default: {settings.default_index_id}).",
    )
    serve_parser.add_argument(
        "--index-dir",
        type=str,
        default=str(settings.index_dir),
        help=f"Indexes base directory (default: {settings.index_dir}).",
    )

    # Command: demo-seed
    demo_parser = subparsers.add_parser(
        "demo-seed", help="Bootstrap local demo corpus and precomputed index offline."
    )
    demo_parser.add_argument(
        "--corpus-dir",
        type=str,
        default=str(settings.corpus_dir),
        help=f"Target corpus directory (default: {settings.corpus_dir}).",
    )
    demo_parser.add_argument(
        "--index-dir",
        type=str,
        default=str(settings.index_dir),
        help=f"Target indexes directory (default: {settings.index_dir}).",
    )
    demo_parser.add_argument(
        "--index-id",
        type=str,
        default=settings.default_index_id,
        help=f"Target search index identifier (default: {settings.default_index_id}).",
    )
    demo_parser.add_argument(
        "--force",
        action="store_true",
        help="Force overwrite/recovery of existing demo artifacts.",
    )

    return parser


def handle_cli_error(exc: Exception) -> int:
    """Format domain exceptions to deterministic stderr messages and return exit code 1."""
    print(f"Error: {exc}", file=sys.stderr)
    return 1


def cmd_version() -> int:
    """Print the application version."""
    print(f"ClinSearch version {__version__}")
    return 0


def cmd_info() -> int:
    """Print application metadata, runtime info, and biomedical research disclaimer."""
    settings = get_settings()
    print("=================================================================")
    print(f"  {settings.app_name} - Biomedical Research Platform")
    print(f"  Version: {__version__}")
    print(f"  Python:  {platform.python_version()} ({platform.platform()})")
    print(f"  Environment: {settings.env}")
    print("=================================================================")
    print("  NOTICE: ClinSearch is an information retrieval & research-support")
    print("  system. It is NOT designed or approved for clinical diagnosis")
    print("  or medical treatment decisions.")
    print("=================================================================")
    return 0


def cmd_config_check() -> int:
    """Validate and display active configuration settings."""
    try:
        settings = get_settings()
        print("Configuration validation: SUCCESS")
        print(f"  App Name:   {settings.app_name}")
        print(f"  Env:        {settings.env}")
        print(f"  Debug:      {settings.debug}")
        print(f"  Log Level:  {settings.log_level}")
        print(f"  Log Format: {settings.log_format}")
        print(f"  Corpus Dir: {settings.corpus_dir}")
        print(f"  Index Dir:  {settings.index_dir}")
        print(f"  Default Index: {settings.default_index_id}")
        print(f"  Generation Mode: {settings.generation_mode}")
        print(f"  Device:     {settings.device}")
        return 0
    except Exception as exc:  # pragma: no cover
        print(f"Configuration validation: FAILED - {exc}", file=sys.stderr)
        return 1


def cmd_ingest(args: argparse.Namespace) -> int:
    """Execute legacy raw literature ingestion workflow from CLI."""
    from clinsearch.data.pubmed import (
        PmidIngestionRequest,
        PubMedIngestionPipeline,
        QueryIngestionRequest,
        RawPubMedStore,
    )

    try:
        raw_store = RawPubMedStore(base_dir=Path(args.raw_dir))
        pipeline = PubMedIngestionPipeline(store=raw_store)

        if args.query:
            query_req = QueryIngestionRequest(
                query=args.query,
                max_results=args.max_results,
                batch_size=args.batch_size,
                save_raw=not args.no_save_raw,
                stop_on_error=args.stop_on_error,
            )
            result = pipeline.ingest_by_query(query_req)
        else:
            pmid_list = tuple(p.strip() for p in args.pmids.split(",") if p.strip())
            pmid_req = PmidIngestionRequest(
                pmids=pmid_list,
                batch_size=args.batch_size,
                save_raw=not args.no_save_raw,
                stop_on_error=args.stop_on_error,
            )
            result = pipeline.ingest_by_pmids(pmid_req)
    except Exception as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print("=================================================================")
    print("  ClinSearch — PubMed Ingestion Summary")
    print(f"  Run ID:            {result.run_id}")
    print(f"  Execution Time:    {result.duration_seconds:.2f}s")
    print(
        f"  Requested PMIDs:   {result.unique_requested_count} "
        f"(total: {result.total_requested_count})"
    )
    print(f"  Ingested Docs:     {len(result.documents)}")
    print(f"  Failed Records:    {len(result.failed_records)}")
    print(f"  Failed Batches:    {len(result.failed_batches)}")
    print(f"  Raw XML Payloads:  {len(result.saved_raw_files)}")
    print("=================================================================")

    if args.manifest_out:
        manifest_path = Path(args.manifest_out)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(result.to_manifest_dict(), indent=2), encoding="utf-8")
        print(f"  Audit manifest written to: {manifest_path}")

    return 0 if (result.is_complete_success or result.is_partial_success) else 1


def cmd_corpus_ingest(args: argparse.Namespace) -> int:
    """Execute DocumentCorpus ingestion workflow from CLI."""
    from clinsearch.data.corpus.ingest import ingest_to_corpus
    from clinsearch.data.corpus.repository import DocumentCorpus
    from clinsearch.data.pubmed import (
        PmidIngestionRequest,
        PubMedIngestionPipeline,
        QueryIngestionRequest,
        RawPubMedStore,
    )

    settings = get_settings()
    corpus_dir = Path(args.corpus_dir)
    corpus = DocumentCorpus(corpus_dir=corpus_dir)

    raw_store = RawPubMedStore(base_dir=settings.data_dir / "raw" / "pubmed")
    pipeline = PubMedIngestionPipeline(store=raw_store)

    req: QueryIngestionRequest | PmidIngestionRequest
    if args.query:
        req = QueryIngestionRequest(query=args.query, max_results=args.max_results)
    else:
        pmids = tuple(p.strip() for p in args.pmids.split(",") if p.strip())
        req = PmidIngestionRequest(pmids=pmids)

    result = ingest_to_corpus(
        pipeline=pipeline,
        corpus=corpus,
        request=req,
        snapshot_id=args.snapshot_id,
    )

    print("=================================================================")
    print("  ClinSearch — Corpus Ingestion Summary")
    print(f"  Corpus Directory:   {corpus_dir}")
    print(f"  Ingested Documents: {result.ingested_count}")
    print(f"  Added Documents:    {result.added_count}")
    print(f"  Duplicate Documents:{result.duplicate_count}")
    print(f"  Conflict Documents: {result.conflict_count}")
    if result.snapshot_id:
        print(f"  Snapshot ID:        {result.snapshot_id}")
    print("=================================================================")
    return 0


def cmd_index_build(args: argparse.Namespace) -> int:
    """Build a snapshot-bound persistent search index."""
    from clinsearch.data.corpus.repository import DocumentCorpus
    from clinsearch.data.embeddings.medcpt import MedCPTEmbedder
    from clinsearch.data.indexing.builder import build_persistent_index

    corpus = DocumentCorpus(corpus_dir=Path(args.corpus_dir))
    embedder = MedCPTEmbedder()

    installed_path = build_persistent_index(
        corpus=corpus,
        snapshot_id=args.snapshot_id,
        output_dir=Path(args.index_dir),
        index_id=args.index_id,
        embedder=embedder,
    )

    print("=================================================================")
    print("  ClinSearch — Persistent Index Build Summary")
    print(f"  Bound Snapshot ID:  {args.snapshot_id}")
    print(f"  Index Directory:    {installed_path}")
    print("  Artifacts:          dense.faiss, lexical.json, chunk_ids.json,")
    print("                      chunks.jsonl, manifest.json")
    print("=================================================================")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Execute search via ClinSearchAppService."""
    from clinsearch.retrieval.models import RerankedCandidate
    from clinsearch.service.app_service import ClinSearchAppService

    app = ClinSearchAppService(
        index_id=args.index_id,
        index_dir=Path(args.index_dir),
    )
    result = app.search(query_text=args.query, top_k=args.top_k)

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0

    total_latency_ms = sum(result.stage_latencies_ms.values())
    print("=================================================================")
    print(f"  ClinSearch — Retrieval Results (Query: '{args.query}')")
    print(f"  Index ID:    {app.index_id}")
    print(f"  Total Time:  {total_latency_ms:.2f}ms")
    print("-----------------------------------------------------------------")
    if not result.candidates:
        print("  No matching candidates found.")
    for cand in result.candidates:
        if isinstance(cand, RerankedCandidate):
            rank = cand.rerank_rank
            score = cand.rerank_score
            stage = "reranked"
        else:
            rank = cand.fusion_rank
            score = cand.fusion_score
            stage = "fused"
        print(f"  [{rank:2d}] Score: {score:.4f} | Chunk: {cand.chunk_id}")
        print(f"       Doc: {cand.document_id} | Stage: {stage}")
        print()
    print("=================================================================")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Execute evidence-grounded RAG via ClinSearchAppService."""
    from clinsearch.service.app_service import ClinSearchAppService

    app = ClinSearchAppService(
        index_id=args.index_id,
        index_dir=Path(args.index_dir),
        generation_mode=args.mode,
    )
    response = app.ask(question=args.question, top_k=args.top_k, mode=args.mode)

    if args.json:
        print(response.model_dump_json(indent=2))
        return 0

    print("=================================================================")
    print("  ClinSearch — Evidence-Grounded Biomedical Answer")
    print(f"  Question:  {args.question}")
    print(f"  Mode:      {response.generation_provenance.provider}")
    print(f"  Latency:   {response.stage_latencies_ms.total_latency_ms:.2f}ms")
    print("-----------------------------------------------------------------")
    if response.insufficient_evidence:
        print(f"  STATUS: ABSTAINED ({response.abstention_type})")
        print(f"  Notice: {response.answer}")
    else:
        print(f"  Answer:\n  {response.answer}\n")
        if response.claims:
            print("  Attributed Claims:")
            for claim in response.claims:
                cites = ", ".join(claim.citations) or "None"
                print(f'    - "{claim.text}" [Citations: {cites}]')
        if response.evidence:
            print("\n  Retrieved Evidence:")
            for ev in response.evidence:
                ev_clean = ev.text.replace("\n", " ")
                preview = ev_clean[:100] + "..." if len(ev_clean) > 100 else ev_clean
                print(f"    [{ev.evidence_id}] Doc: {ev.document_id} | Preview: {preview}")
    print("=================================================================")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Execute benchmark evaluation across retrieval or RAG."""
    from clinsearch.evaluation.datasets import load_qrels_from_json
    from clinsearch.evaluation.evaluator import RetrievalEvaluator
    from clinsearch.evaluation.models import EvaluationReport, RetrievalRun
    from clinsearch.evaluation.rag_evaluator import RagEvaluator
    from clinsearch.evaluation.rag_models import RagEvalDataset, RagEvaluationReport, RagRun
    from clinsearch.service.app_service import ClinSearchAppService

    # 0. Handle BEIR benchmark mode
    if args.mode == "beir":
        if args.dataset != "scifact":
            print(
                f"Error [Unsupported Dataset]: BEIR dataset '{args.dataset}' is not supported. "
                "Supported datasets: 'scifact'",
                file=sys.stderr,
            )
            return 1
        from clinsearch.evaluation.scifact_benchmark import run_scifact_benchmark

        run_scifact_benchmark(
            data_dir="data",
            results_dir="results",
            smoke_test=getattr(args, "smoke_test", False),
        )
        return 0

    # 1. Resolve benchmark path
    if args.benchmark:
        benchmark_path = Path(args.benchmark)
    elif args.mode == "rag":
        benchmark_path = Path("tests/fixtures/eval/biomedical_rag_eval_v1.json")
    else:
        benchmark_path = Path("tests/fixtures/eval/biomedical_qrels_v1.json")

    # 2. Validate benchmark path
    if not benchmark_path.is_file():
        print(
            f"Error [Benchmark Not Found]: Benchmark file not found at '{benchmark_path}'",
            file=sys.stderr,
        )
        return 1

    app = ClinSearchAppService()
    report: EvaluationReport | RagEvaluationReport

    if args.mode == "retrieval":
        dataset = load_qrels_from_json(benchmark_path)
        top_k = args.top_k or 10

        query_ids = list(dataset.get_query_qrels().keys())
        results = []
        for qid in query_ids:
            # Query text defaults to query_id if external queries aren't paired
            res = app.search(query_text=qid, top_k=top_k, query_id=qid)
            results.append(res)

        run = RetrievalRun(
            run_id=f"eval_run_{uuid.uuid4().hex[:8]}",
            dataset_id=dataset.dataset_id,
            results=tuple(results),
        )
        evaluator = RetrievalEvaluator()
        report = evaluator.evaluate_run(run=run, qrels=dataset)
    else:  # mode == "rag"
        content = benchmark_path.read_text(encoding="utf-8")
        rag_dataset = RagEvalDataset.model_validate(json.loads(content))
        top_k = args.top_k or 5

        responses = []
        for item in rag_dataset.items:
            resp = app.ask(question=item.question, top_k=top_k, query_id=item.query_id)
            responses.append(resp)

        rag_run = RagRun(
            run_id=f"eval_rag_{uuid.uuid4().hex[:8]}",
            dataset_id=rag_dataset.dataset_id,
            responses=tuple(responses),
        )
        rag_evaluator = RagEvaluator()
        report = rag_evaluator.evaluate_run(run=rag_run, dataset=rag_dataset)

    # 3. Output handling
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    if args.json:
        print(report.model_dump_json(indent=2))
        return 0

    print("=================================================================")
    print(f"  ClinSearch — Benchmark Evaluation ({args.mode.upper()})")
    print(f"  Benchmark File:  {benchmark_path}")
    print(f"  Dataset ID:      {report.dataset_id}")
    print(f"  Dataset Version: {report.dataset_version}")
    print("-----------------------------------------------------------------")
    print("  Aggregate Metrics:")
    for metric_name, score in report.metrics.items():
        score_str = f"{score:.4f}" if score is not None else "N/A"
        print(f"    - {metric_name:<30}: {score_str}")
    print("=================================================================")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Launch FastAPI application server and interactive literature dashboard."""
    import os

    import uvicorn

    from clinsearch.api.app import create_app

    host = args.host
    port = args.port
    reload = args.reload
    index_id = args.index_id
    index_dir = Path(args.index_dir) if args.index_dir else None
    mode = args.mode

    if not reload:
        app = create_app(
            index_id=index_id,
            index_dir=index_dir,
            generation_mode=mode,
        )
        uvicorn.run(app, host=host, port=port)
    else:
        # Propagate configuration to reload child process via environment variables
        if index_id:
            os.environ["CLINSEARCH_DEFAULT_INDEX_ID"] = index_id
        if index_dir:
            os.environ["CLINSEARCH_INDEX_DIR"] = str(index_dir)
        if mode:
            os.environ["CLINSEARCH_GENERATION_MODE"] = mode
        if host:
            os.environ["CLINSEARCH_SERVER_HOST"] = host
        if port:
            os.environ["CLINSEARCH_SERVER_PORT"] = str(port)
            if "PORT" in os.environ:
                os.environ["PORT"] = str(port)

        get_settings.cache_clear()

        uvicorn.run(
            "clinsearch.api.app:create_app",
            host=host,
            port=port,
            reload=True,
            factory=True,
        )
    return 0


def cmd_demo_seed(args: argparse.Namespace) -> int:
    """Bootstrap demo corpus and precomputed hybrid index with zero network requests."""
    from clinsearch.demo.seed import run_demo_seed

    res = run_demo_seed(
        corpus_dir=Path(args.corpus_dir),
        index_dir=Path(args.index_dir),
        index_id=args.index_id,
        force=args.force,
    )

    print("=================================================================")
    print("  ClinSearch — Demo Seed Bootstrap Summary")
    print(f"  Status:            {res.status.upper()}")
    print(f"  Message:           {res.message}")
    print(f"  Documents Seeded:  {res.documents_seeded}")
    print(f"  Chunks Indexed:    {res.chunks_indexed}")
    print(f"  Snapshot ID:       {res.snapshot_id}")
    print(f"  Snapshot Digest:   {res.snapshot_digest}")
    print(f"  Index ID:          {res.index_id}")
    print(f"  Corpus Directory:  {res.corpus_dir}")
    print(f"  Index Directory:   {res.index_dir}")
    print("=================================================================")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "version":
            return cmd_version()
        if args.command == "info":
            return cmd_info()
        if args.command == "config-check":
            return cmd_config_check()
        if args.command == "ingest":
            return cmd_ingest(args)
        if args.command == "corpus":
            if args.corpus_action == "ingest":
                return cmd_corpus_ingest(args)
            parser.print_help()
            return 0
        if args.command == "index":
            if args.index_action == "build":
                return cmd_index_build(args)
            parser.print_help()
            return 0
        if args.command == "search":
            return cmd_search(args)
        if args.command == "ask":
            return cmd_ask(args)
        if args.command == "eval":
            return cmd_eval(args)
        if args.command == "serve":
            return cmd_serve(args)
        if args.command == "demo-seed":
            return cmd_demo_seed(args)
    except Exception as exc:
        return handle_cli_error(exc)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
