"""Render the TUI with representative events and dump the screen.

    uv run python scripts/preview_tui.py           # print the screen as text
    uv run python scripts/preview_tui.py --svg out.svg

Lets the layout be checked without a real (slow, paid) run.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("GEMINI_API_KEY", "preview")
os.environ.setdefault("ARISTOTLE_MOCK", "1")

from agent.config import Config  # noqa: E402
from agent.context import ResearchContext  # noqa: E402
from agent.events import RunEvent  # noqa: E402
from tui.app import ResearchApp  # noqa: E402
from tui.widgets import ClaimTree  # noqa: E402

SCRIPT: list[RunEvent] = [
    RunEvent("run_start", "Prove a tight bound for prophet inequalities with cost c>1"),
    RunEvent("iteration", "iteration 1/40"),
    RunEvent("tool", "arxiv: prophet inequality", detail={"tool": "arxiv_search"}),
    RunEvent("info", "Loaded arXiv:2210.00655 as paper_id='arxiv-2210-00655' (84,525 chars)"),
    RunEvent("role_start", "Survey known bounds for non-IID prophet settings",
             role="survey_literature", depth=1),
    RunEvent("role_end", "Best known: 1/2 for general distributions (Krengel-Sucheston); "
             "tight. With a fixed cost factor no bound is known.",
             role="survey_literature", depth=1),
    RunEvent("iteration", "iteration 2/40"),
    RunEvent("role_start", "Falsify: threshold policy achieves 1/(2c) for all c>1",
             role="hunt_counterexample", depth=1),
    RunEvent("tool", "sweeping 40,000 assignments over n, c",
             detail={"tool": "search_counterexample"}),
    RunEvent("role_end", "No counterexample in 40,000 cases. Evidence, not proof.",
             role="hunt_counterexample", depth=1),
    RunEvent("iteration", "iteration 3/40"),
    RunEvent("role_start", "Prove: threshold policy achieves 1/(2c)",
             role="prove_lemma", depth=1),
    RunEvent("tool", "loogle: ENNReal.tsum_le", detail={"tool": "loogle_search"}),
    RunEvent("aristotle_start", "Formalize the following lemma in Lean 4 and prove it.",
             detail={"project_id": "prj_8f21"}),
    RunEvent("aristotle_event", "THINKING: decomposing the expectation",
             detail={"event_type": "THINKING"}),
    RunEvent("aristotle_event", "EDITING_FILE: Prophet/Threshold.lean",
             detail={"event_type": "EDITING_FILE"}),
    RunEvent("aristotle_event", "RUNNING_LEAN: building",
             detail={"event_type": "RUNNING_LEAN"}),
    RunEvent("aristotle_event", "PROVING: main inequality",
             detail={"event_type": "PROVING"}),
]


async def render(svg_path: str | None) -> None:
    config = Config.from_env()
    app = ResearchApp(config)

    async with app.run_test(size=(120, 34)) as pilot:
        research = ResearchContext("Prophet inequalities with a fixed cost factor c > 1")
        thm = research.add_claim(
            "theorem", "Threshold policy achieves 1/(2c) in the general prophet setting.",
            claim_id="thm:main")
        lem1 = research.add_claim(
            "lemma", "The cost-adjusted stopping rule is well defined.",
            claim_id="lem:welldef", depends_on=[thm])
        lem2 = research.add_claim(
            "lemma", "Expected reward dominates c^{-1} times the prophet value.",
            claim_id="lem:dominate", depends_on=[thm])
        lem3 = research.add_claim(
            "lemma", "Tightness: no policy beats 1/(2c).", claim_id="lem:tight",
            depends_on=[thm])
        research.set_status(lem1, "verified", lean_code="theorem welldef : True := trivial")
        research.set_status(lem2, "verifying")
        research.set_status(lem3, "assumed", note="taken as hypothesis pending proof")

        app.claim_tree.research = research
        app.query_one(ClaimTree).research = research

        for event in SCRIPT:
            app._apply_event(event)
            await pilot.pause()

        app.status_bar.start_blocking("Aristotle proving")
        app.status_bar.blocking_since -= 247  # show a wait already in progress
        app.status_bar.set_iteration("iteration 3/40")
        app.status_bar.budget.record(_FakeUsage())
        app.status_bar.refresh_status()
        app.claim_tree.refresh_claims()
        await pilot.pause()

        if svg_path:
            Path(svg_path).write_text(app.export_screenshot(), encoding="utf-8")
            print(f"wrote {svg_path}")
        else:
            # Strip the SVG wrapper down to the text spans so the layout can be
            # eyeballed in a terminal.
            import re
            from html import unescape

            svg = app.export_screenshot()
            for match in re.finditer(r"<text[^>]*>(.*?)</text>", svg, re.DOTALL):
                print(unescape(re.sub(r"<[^>]+>", "", match.group(1))).rstrip())


class _FakeUsage:
    """Stands in for rlm's UsageSummary so the status bar has numbers."""

    def __init__(self):
        self.model_usage_summaries = {"gemini": type("M", (), {"total_calls": 17})()}

    total_cost = 1.8342
    total_input_tokens = 412_889
    total_output_tokens = 38_104


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--svg", help="save an SVG screenshot here instead of printing")
    args = parser.parse_args()
    asyncio.run(render(args.svg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
