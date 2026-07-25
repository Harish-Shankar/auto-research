"""Live Aristotle smoke test.

Sends one trivially-true lemma through the real API and checks the whole path:
project creation, SSE progress, terminal status, result tarball, Lean
extraction, claim writeback, and the dedupe cache.

    uv run python scripts/smoke_aristotle.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.context import ResearchContext  # noqa: E402
from agent.events import EventBus, RunEvent  # noqa: E402
from tools.aristotle import AristotleClient  # noqa: E402

STATEMENT = r"For every natural number $n$, $\sum_{k=1}^{n} k = \frac{n(n+1)}{2}$."


def main() -> int:
    started = time.time()
    bus = EventBus()

    def show(event: RunEvent) -> None:
        stamp = f"{time.time() - started:7.1f}s"
        if event.kind == "aristotle_event":
            print(f"  {stamp}  {event.message[:110]}", flush=True)
        else:
            print(f"* {stamp}  [{event.kind}] {event.message[:110]}", flush=True)

    bus.subscribe(show)

    research = ResearchContext("Smoke test: Gauss sum.")
    client = AristotleClient(
        bus, research, workdir=Path("runs/smoke/aristotle"), mock=False
    )

    print(f"Submitting: {STATEMENT}\n", flush=True)
    result = client.formalize_claim(STATEMENT, kind="lemma")

    print("\n" + "=" * 70)
    print(f"status        : {result['status']}")
    print(f"task_status   : {result['task_status']}")
    print(f"elapsed       : {result['elapsed_seconds']}s")
    print(f"project_id    : {result['project_id']}")
    print(f"summary       : {result['summary'][:400]}")
    print(f"lean ({len(result['lean_code'])} chars):")
    print(result["lean_code"][:1500] or "  (none)")
    print("=" * 70)

    print("\nClaim graph:")
    print(research.claims_table())

    print("\nRe-submitting the identical statement (must hit cache)...")
    t0 = time.time()
    again = client.formalize_claim(STATEMENT + "  ", kind="lemma")
    print(f"  returned in {time.time() - t0:.3f}s, project_id={again['project_id']}")

    ok = (
        result["status"] in {"verified", "refuted"}
        and bool(result["lean_code"].strip())
        and again["project_id"] == result["project_id"]
        and time.time() - t0 < 1.0
    )
    print("\nSMOKE TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
