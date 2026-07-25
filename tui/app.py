"""Textual front end.

The whole agent run executes in one ``@work(thread=True)`` worker. Every
Aristotle call inside it blocks -- deliberately -- but because the run owns a
worker thread rather than the event loop, the UI keeps redrawing, the elapsed
timer keeps ticking, and Aristotle's SSE events keep landing in the transcript.

Events arrive on worker threads and must be applied on the UI thread, so the bus
subscriber hops via ``call_from_thread`` whenever it is not already there.
"""

from __future__ import annotations

import threading
from pathlib import Path

from rich.markup import escape
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, Input, Static

from agent.budget import RunBudget
from agent.config import Config
from agent.context import ResearchContext
from agent.events import EventBus, RunEvent
from agent.root import ResearchRun, build_run
from tui.widgets import ClaimTree, StatusBar, Transcript

WELCOME = """\
[bold]Theoretical CS / Mathematics Research Agent[/bold]

Recursive language model over a shared research context, with Aristotle
autoformalization. Aristotle calls block until they finish.

Attach sources first (optional), then ask your question:
  [cyan]/arxiv 2210.00655[/cyan]         attach an arXiv paper
  [cyan]/pdf https://.../x.pdf[/cyan]    attach any PDF
  [cyan]/sources[/cyan]                  list what is attached
  [cyan]/quit[/cyan]                     exit

Anything else is taken as the research question and starts the run.
"""


class ResearchApp(App):
    CSS = """
    Screen { layout: vertical; }
    #body { height: 1fr; }
    #claims {
        width: 38;
        border-right: solid $accent;
        overflow-y: auto;
    }
    #right { width: 1fr; }
    #transcript { height: 1fr; padding: 0 1; }
    StatusBar {
        height: 1;
        background: $panel;
        color: $text;
    }
    Input { dock: bottom; }
    """

    BINDINGS = [("ctrl+c", "quit", "Quit")]

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()
        self.config = config or Config.from_env()
        self.bus = EventBus()
        self.run: ResearchRun | None = None
        self.busy = False
        self.pending_sources: list[str] = []
        # A placeholder context so the claim tree has something to render
        # before a run exists.
        self._placeholder = ResearchContext("(no run yet)")

    # -- layout -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="body"):
            yield ClaimTree(self._placeholder, id="claims")
            with Vertical(id="right"):
                yield Transcript(id="transcript")
        yield StatusBar(RunBudget())
        yield Input(placeholder="Research question, or /arxiv <id>, /pdf <url>, /quit")
        yield Footer()

    def on_mount(self) -> None:
        self.transcript.write_markup(WELCOME)
        missing = self.config.missing_keys()
        if missing:
            self.transcript.write_markup(
                f"\n[bold red]Missing credentials:[/bold red] {', '.join(missing)}\n"
                "Set them in .env before starting a run "
                "(or set ARISTOTLE_MOCK=1 to run without Aristotle).\n"
            )
        self.bus.subscribe(self._on_event)

    # -- convenience accessors -------------------------------------------
    @property
    def transcript(self) -> Transcript:
        return self.query_one(Transcript)

    @property
    def claim_tree(self) -> ClaimTree:
        return self.query_one(ClaimTree)

    @property
    def status_bar(self) -> StatusBar:
        return self.query_one(StatusBar)

    # -- input ------------------------------------------------------------
    def on_input_submitted(self, message: Input.Submitted) -> None:
        text = message.value.strip()
        message.input.value = ""
        if not text:
            return

        if text in {"/quit", "/exit"}:
            self.exit()
            return
        if text == "/sources":
            self._show_sources()
            return
        if text.startswith(("/arxiv ", "/pdf ")):
            self._attach_source(text)
            return
        if text.startswith("/"):
            self.transcript.write_markup(f"[red]Unknown command: {escape(text)}[/red]")
            return

        if self.busy:
            # Blocking by design: there is no mid-run redirect channel.
            self.transcript.write_markup(
                "[yellow]A run is already in progress. This build runs one "
                "research task at a time; wait for it to finish or Ctrl+C to quit."
                "[/yellow]"
            )
            return

        self.start_run(text)

    def _attach_source(self, text: str) -> None:
        if self.busy:
            self.transcript.write_markup(
                "[yellow]Sources must be attached before the run starts.[/yellow]"
            )
            return
        self.pending_sources.append(text)
        self.transcript.write_markup(f"[green]Queued source:[/green] {escape(text)}")

    def _show_sources(self) -> None:
        if not self.pending_sources:
            self.transcript.write_markup("[dim]No sources attached.[/dim]")
            return
        listing = "\n".join(f"  {escape(s)}" for s in self.pending_sources)
        self.transcript.write_markup(f"[bold]Attached sources:[/bold]\n{listing}")

    # -- the run ----------------------------------------------------------
    def start_run(self, question: str) -> None:
        self.busy = True
        # The question is user text and routinely contains brackets ("x in
        # [0,1]"), which console markup would try to parse as a tag.
        self.transcript.write_markup(f"\n[bold]Question:[/bold] {escape(question)}\n")
        self.run = build_run(question, self.config, self.bus)
        self.claim_tree.research = self.run.research
        self.status_bar.budget = self.run.budget
        self.claim_tree.refresh_claims()
        self.transcript.write_markup(
            f"[dim]Run directory: {self.run.run_dir}[/dim]\n"
        )
        self._execute(self.run, list(self.pending_sources))

    @work(exclusive=True, thread=True)
    def _execute(self, run: ResearchRun, sources: list[str]) -> None:
        """Runs off the UI thread; everything inside may block freely."""
        try:
            for source in sources:
                command, _, argument = source.partition(" ")
                argument = argument.strip()
                if command == "/arxiv":
                    message = run.literature.load_arxiv(argument)
                else:
                    message = run.literature.load_pdf(argument)
                run.bus.emit(RunEvent("info", message))

            result = run.completion()
            summary = (result.response or "(no final answer)").strip()
            run.bus.emit(
                RunEvent("info", f"\nFINAL ANSWER\n{summary}", detail={"final": True})
            )
            if run.writer.accepted_path:
                run.bus.emit(
                    RunEvent("info", f"Proof written to {run.writer.accepted_path}")
                )
            else:
                run.bus.emit(
                    RunEvent(
                        "error",
                        "Run ended without an accepted proof document.",
                    )
                )
        except Exception as exc:  # noqa: BLE001 - surface, never crash the TUI
            run.bus.emit(RunEvent("error", f"Run failed: {type(exc).__name__}: {exc}"))
        finally:
            self.call_from_thread(self._finish_run)

    def _finish_run(self) -> None:
        self.busy = False
        self.status_bar.stop_blocking()
        self.claim_tree.refresh_claims()

    # -- events -----------------------------------------------------------
    def _on_event(self, event: RunEvent) -> None:
        """Bus callback. May be called from any thread."""
        if threading.current_thread() is threading.main_thread():
            self._apply_event(event)
        else:
            self.call_from_thread(self._apply_event, event)

    def _apply_event(self, event: RunEvent) -> None:
        self.transcript.add_event(event)

        if event.kind == "iteration":
            self.status_bar.set_iteration(event.message)
        elif event.kind == "aristotle_start":
            self.status_bar.start_blocking("Aristotle proving")
        elif event.kind == "aristotle_end":
            self.status_bar.stop_blocking()
        elif event.kind == "role_start" and event.role:
            self.status_bar.start_blocking(event.role)
        elif event.kind == "role_end":
            self.status_bar.stop_blocking()

        if event.kind in {"claim_update", "role_end", "aristotle_end", "run_end"}:
            self.claim_tree.refresh_claims()


def main(config: Config | None = None) -> None:
    ResearchApp(config).run()


if __name__ == "__main__":
    main()
