"""Entry point.

    uv run python main.py                       launch the TUI
    uv run python main.py -q "question"         headless run, no TUI
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TCS/maths research agent (recursive LM + Aristotle)"
    )
    parser.add_argument("-q", "--question", help="run headless on this question")
    parser.add_argument(
        "--arxiv", action="append", default=[], metavar="ID", help="attach an arXiv paper"
    )
    parser.add_argument(
        "--pdf", action="append", default=[], metavar="URL", help="attach a PDF"
    )
    parser.add_argument("--root-model", help="override ROOT_MODEL")
    parser.add_argument("--sub-model", help="override SUB_MODEL")
    parser.add_argument("--max-budget", type=float, help="stop after this much spend (USD)")
    parser.add_argument(
        "--mock-aristotle",
        action="store_true",
        help="stub out Aristotle (no Aristotle API key needed)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> int:
    load_dotenv()
    args = build_parser().parse_args()

    from agent.config import Config

    config = Config.from_env(
        root_model=args.root_model,
        sub_model=args.sub_model,
        max_budget=args.max_budget,
        verbose=args.verbose or None,
    )
    if args.mock_aristotle:
        config.aristotle_mock = True

    missing = config.missing_keys()
    if missing:
        print(f"Missing credentials: {', '.join(missing)}", file=sys.stderr)
        print("Set them in .env (see .env.example).", file=sys.stderr)
        if args.question:
            return 1
        print("Starting the TUI anyway; runs will fail until they are set.\n")

    if args.question:
        from scripts.headless import run_headless

        return run_headless(args.question, config, arxiv=args.arxiv, pdfs=args.pdf)

    from tui.app import main as tui_main

    tui_main(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
