"""Command-line interface for the Financial Report QA Agent."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finqa",
        description="AI-driven financial report question-answering agent.",
    )
    parser.add_argument(
        "--db",
        default="financial_reports.db",
        metavar="PATH",
        help="Path to the SQLite database file (default: financial_reports.db).",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="OpenAI model to use (default: gpt-4o-mini).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    ingest_p = sub.add_parser("ingest", help="Ingest a PDF or Markdown report.")
    ingest_p.add_argument("path", help="Path to the report file (.pdf or .md).")

    # query
    query_p = sub.add_parser("query", help="Ask a question about ingested reports.")
    query_p.add_argument("question", help="Natural-language question.")
    query_p.add_argument(
        "--company",
        default=None,
        help="Restrict to a specific company (optional).",
    )
    query_p.add_argument(
        "--no-retrieval",
        action="store_true",
        help="Disable passage retrieval; use SQL results only.",
    )
    query_p.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output full result as JSON.",
    )

    # list
    sub.add_parser("list", help="List all ingested reports.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``finqa`` CLI."""
    # Load .env before argument parsing
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except ImportError:
        pass

    parser = _build_parser()
    args = parser.parse_args(argv)

    from src.agent import FinancialReportAgent

    with FinancialReportAgent(db_path=args.db, model=args.model) as agent:
        if args.command == "ingest":
            path = Path(args.path)
            if not path.exists():
                print(f"Error: file not found: {path}", file=sys.stderr)
                return 1
            report_id = agent.ingest(path)
            print(f"Ingested report with ID {report_id}.")

        elif args.command == "query":
            result = agent.query(
                question=args.question,
                company=args.company,
                use_retrieval=not args.no_retrieval,
            )
            if args.json_output:
                # Remove passages text to keep JSON manageable
                print(json.dumps(result, indent=2, default=str))
            else:
                print(f"\nQuestion : {result['question']}")
                print(f"SQL      : {result['sql']}")
                print(f"\nAnswer   :\n{result['answer']}")

        elif args.command == "list":
            reports = agent.list_reports()
            if not reports:
                print("No reports ingested yet.")
            else:
                for r in reports:
                    print(
                        f"[{r['id']:>4}] {r['company']:30s} | {r['period']:20s} | "
                        f"{r['report_type']:10s} | {r['source_path']}"
                    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
