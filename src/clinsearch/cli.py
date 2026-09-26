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

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
