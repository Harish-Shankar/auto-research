"""TUI widgets: claim tree, transcript, status bar."""

from __future__ import annotations

import time

from rich.text import Text
from textual.reactive import reactive
from textual.widgets import RichLog, Static, Tree

from agent.budget import RunBudget
from agent.context import _STATUS_GLYPH, ResearchContext
from agent.events import RunEvent

STATUS_STYLE = {
    "conjectured": "dim",
    "verifying": "yellow",
    "verified": "bold green",
    "refuted": "bold red",
    "failed": "red",
    "assumed": "cyan",
}

ROLE_STYLE = {
    "survey_literature": "blue",
    "prove_lemma": "magenta",
    "hunt_counterexample": "yellow",
    "rlm_query": "dim",
}

KIND_STYLE = {
    "run_start": "bold white",
    "run_end": "bold white",
    "iteration": "bold cyan",
    "role_start": "bold magenta",
    "role_iter": "dim magenta",
    "role_end": "magenta",
    "aristotle_start": "bold yellow",
    "aristotle_event": "dim yellow",
    "aristotle_end": "bold yellow",
    "claim_update": "green",
    "tool": "blue",
    "error": "bold red",
    "info": "white",
}


class ClaimTree(Tree):
    """Live view of the claim graph, indented by dependency."""

    def __init__(self, research: ResearchContext, id: str | None = None) -> None:  # noqa: A002
        super().__init__("Claims", id=id)
        self.research = research
        self.show_root = True
        self.guide_depth = 2

    def on_mount(self) -> None:
        self.root.expand()

    def refresh_claims(self) -> None:
        """Rebuild from the shared context. Cheap enough to call per event."""
        self.root.remove_children()
        claims = self.research.claims()
        if not claims:
            self.root.add_leaf(Text("(none yet)", style="dim"))
            self.root.label = Text("Claims", style="bold")
            return

        by_id = {c.claim_id: c for c in claims}
        children: dict[str, list[str]] = {c.claim_id: [] for c in claims}
        roots: list[str] = []
        for claim in claims:
            parents = [d for d in claim.depends_on if d in by_id]
            if parents:
                children[parents[0]].append(claim.claim_id)
            else:
                roots.append(claim.claim_id)

        def label(cid: str) -> Text:
            claim = by_id[cid]
            style = STATUS_STYLE.get(claim.status, "white")
            text = Text()
            text.append(f"{claim.glyph} ", style=style)
            text.append(f"{claim.claim_id} ", style="bold")
            text.append(f"({claim.status})", style=style)
            return text

        def add(parent, cid: str, seen: set[str]) -> None:
            if cid in seen:  # dependency cycles must not recurse forever
                return
            seen.add(cid)
            node = parent.add(label(cid), expand=True)
            for child in children.get(cid, []):
                add(node, child, seen)

        seen: set[str] = set()
        for cid in roots:
            add(self.root, cid, seen)

        # Every claim must appear somewhere. A dependency cycle leaves no node
        # without a parent, so `roots` comes back empty and nothing would
        # render at all; anything still unseen is promoted to the top level.
        for claim in claims:
            if claim.claim_id not in seen:
                add(self.root, claim.claim_id, seen)

        counts: dict[str, int] = {}
        for claim in claims:
            counts[claim.status] = counts.get(claim.status, 0) + 1
        # Glyphs, not initials: "verified" and "verifying" share a first letter.
        tally = " ".join(
            f"{v}{_STATUS_GLYPH.get(k, '?')}" for k, v in sorted(counts.items())
        )
        self.root.label = Text(f"Claims ({len(claims)}: {tally})", style="bold")


class Transcript(RichLog):
    """Scrolling event log. Subagent frames are indented under the root."""

    def __init__(self, id: str | None = None) -> None:  # noqa: A002
        # markup=True affects only the plain strings we write ourselves; run
        # events are written as Rich Text objects, which bypass markup parsing
        # and so cannot be corrupted by brackets in model output.
        super().__init__(
            wrap=True, markup=True, highlight=False, auto_scroll=True, id=id
        )
        self._started = time.time()

    def write_markup(self, text: str) -> None:
        """Write a console-markup string (our own UI chrome, never model text)."""
        self.write(text)

    def add_event(self, event: RunEvent) -> None:
        # Subagent output is noisy at iteration granularity; keep the frame
        # boundaries and drop the per-iteration ticks.
        if event.kind == "role_iter":
            return

        stamp = f"{event.ts - self._started:6.1f}s"
        indent = "  " * min(event.depth, 4)
        style = KIND_STYLE.get(event.kind, "white")
        if event.role:
            style = ROLE_STYLE.get(event.role, style)

        line = Text()
        line.append(f"{stamp} ", style="dim")
        line.append(indent)

        if event.kind == "iteration":
            line.append(f"── {event.message} ", style="bold cyan")
            self.write(line)
            return
        if event.kind == "role_start":
            line.append(f"▶ {event.role}: ", style=f"bold {style}")
            line.append(event.message, style=style)
            self.write(line)
            return
        if event.kind == "role_end":
            line.append(f"◀ {event.role}: ", style=f"bold {style}")
            line.append(event.message.replace("\n", " ")[:200], style=style)
            self.write(line)
            return
        if event.kind == "aristotle_start":
            line.append("⚙ Aristotle: ", style="bold yellow")
            line.append(event.message, style="yellow")
            self.write(line)
            return
        if event.kind == "aristotle_end":
            line.append("⚙ Aristotle done: ", style="bold yellow")
            line.append(event.message, style="yellow")
            self.write(line)
            return
        if event.kind == "claim_update":
            line.append("✎ ", style="green")
            line.append(event.message, style="green")
            self.write(line)
            return

        prefix = {"error": "✗ ", "tool": "· ", "aristotle_event": "  "}.get(event.kind, "")
        line.append(prefix, style=style)
        line.append(event.message.replace("\n", " ")[:400], style=style)
        self.write(line)


class StatusBar(Static):
    """Elapsed time, spend, and whatever is currently blocking."""

    blocking = reactive("")
    blocking_since = reactive(0.0)

    def __init__(self, budget: RunBudget) -> None:
        super().__init__("")
        self.budget = budget
        self._started = time.time()
        self._iteration = ""

    def on_mount(self) -> None:
        self.set_interval(1.0, self.refresh_status)

    def set_iteration(self, text: str) -> None:
        self._iteration = text

    def start_blocking(self, what: str) -> None:
        self.blocking = what
        self.blocking_since = time.time()

    def stop_blocking(self) -> None:
        self.blocking = ""
        self.blocking_since = 0.0

    def refresh_status(self) -> None:
        elapsed = time.time() - self._started
        totals = self.budget.totals()
        text = Text()
        text.append(f" {elapsed / 60:.0f}m{elapsed % 60:02.0f}s ", style="bold")
        text.append("│ ", style="dim")
        text.append(f"{totals} ", style="cyan")
        if self._iteration:
            text.append("│ ", style="dim")
            text.append(f"{self._iteration} ", style="bold cyan")
        if self.blocking:
            waited = time.time() - self.blocking_since
            text.append("│ ", style="dim")
            text.append(f"⏳ {self.blocking} ({waited:.0f}s)", style="bold yellow")
        self.update(text)
