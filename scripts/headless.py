"""Headless run: the same agent, printing to stdout instead of a TUI.

Useful for debugging the agent without the UI in the way, and for CI.
"""

from __future__ import annotations

import time
from pathlib import Path

from agent.config import Config
from agent.events import EventBus, RunEvent
from agent.root import build_run


def make_printer(started: float, verbose: bool = False):
    def printer(event: RunEvent) -> None:
        if event.kind == "role_iter" and not verbose:
            return
        if event.kind == "aristotle_event" and not verbose:
            return
        stamp = f"{time.time() - started:7.1f}s"
        indent = "  " * min(event.depth, 4)
        tag = f"[{event.role}]" if event.role else f"[{event.kind}]"
        message = event.message.replace("\n", " ")[:300]
        print(f"{stamp} {indent}{tag} {message}", flush=True)

    return printer


def run_headless(
    question: str,
    config: Config | None = None,
    *,
    arxiv: list[str] | None = None,
    pdfs: list[str] | None = None,
) -> int:
    config = config or Config.from_env()
    started = time.time()
    bus = EventBus()
    bus.subscribe(make_printer(started, config.verbose))

    run = build_run(question, config, bus)
    print(f"Run directory: {run.run_dir}\n", flush=True)

    for ident in arxiv or []:
        print(run.literature.load_arxiv(ident), flush=True)
    for url in pdfs or []:
        print(run.literature.load_pdf(url), flush=True)

    result = run.completion()

    print("\n" + "=" * 72)
    print("FINAL ANSWER\n")
    print(result.response or "(no final answer)")
    print("\n" + "=" * 72)
    print(run.research.claims_table())
    print(f"\nSpend: {run.budget.totals()}")
    print(f"Elapsed: {time.time() - started:.0f}s")

    proof: Path | None = run.writer.accepted_path
    if proof and proof.exists():
        print(f"Proof: {proof} ({proof.stat().st_size:,} bytes)")
        return 0

    print("No accepted proof document was produced.")
    return 2
