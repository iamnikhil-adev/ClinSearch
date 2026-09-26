"""Command-line interface entry point for ClinSearch."""

import argparse
import platform
import sys

from clinsearch import __version__
from clinsearch.core.config import get_settings


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""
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

    # Command: ingest
    ingest_parser = subparsers.add_parser(
        "ingest", help="Ingest PubMed literature by search query or target PMIDs."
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

    return parser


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
        return 0
    except Exception as exc:  # pragma: no cover
        print(f"Configuration validation: FAILED - {exc}", file=sys.stderr)
        return 1


def cmd_ingest(args: argparse.Namespace) -> int:
    """Execute literature ingestion workflow from CLI."""
    import json
    from pathlib import Path

    from clinsearch.data.pubmed import (
        PmidIngestionRequest,
        PubMedIngestionPipeline,
        QueryIngestionRequest,
        RawPubMedStore,
    )

    raw_store = RawPubMedStore(base_dir=Path(args.raw_dir))
    pipeline = PubMedIngestionPipeline(store=raw_store)

    try:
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


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        return cmd_version()
    if args.command == "info":
        return cmd_info()
    if args.command == "config-check":
        return cmd_config_check()
    if args.command == "ingest":
        return cmd_ingest(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
