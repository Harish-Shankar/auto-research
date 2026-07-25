"""TUI tests driven through Textual's pilot harness.

These exercise the real widget tree, not mocks: if the CSS selectors, widget
constructors or event wiring break, these fail.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from agent.budget import RunBudget
from agent.config import Config
from agent.context import ResearchContext
from agent.events import RunEvent
from tui.app import ResearchApp
from tui.widgets import ClaimTree, StatusBar, Transcript

pytestmark = pytest.mark.asyncio


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setenv("ARISTOTLE_MOCK", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    return Config.from_env()


async def test_app_mounts_with_all_panes(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        assert app.query_one(ClaimTree)
        assert app.query_one(Transcript)
        assert app.query_one(StatusBar)
        await pilot.pause()


async def test_welcome_and_no_missing_key_warning(config):
    app = ResearchApp(config)
    async with app.run_test():
        assert app.config.missing_keys() == []


async def test_missing_credentials_are_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ARISTOTLE_MOCK", raising=False)
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    cfg = Config.from_env()
    cfg.aristotle_mock = False
    app = ResearchApp(cfg)
    async with app.run_test():
        assert "GEMINI_API_KEY" in cfg.missing_keys()


async def test_slash_commands_queue_sources(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        inp = app.query_one("Input")
        inp.value = "/arxiv 2210.00655"
        await pilot.press("enter")
        await pilot.pause()
        assert app.pending_sources == ["/arxiv 2210.00655"]

        inp.value = "/pdf https://example.com/x.pdf"
        await pilot.press("enter")
        await pilot.pause()
        assert len(app.pending_sources) == 2

        # A queued source must not start a run.
        assert app.busy is False
        assert app.run is None


async def test_unknown_command_does_not_start_a_run(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        app.query_one("Input").value = "/bogus"
        await pilot.press("enter")
        await pilot.pause()
        assert app.run is None
        assert app.busy is False


async def test_empty_input_is_ignored(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        app.query_one("Input").value = "   "
        await pilot.press("enter")
        await pilot.pause()
        assert app.run is None


async def test_claim_tree_renders_statuses(config):
    """The tree must reflect the shared context, including dependencies."""
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        research = ResearchContext("q")
        parent = research.add_claim("theorem", "Main theorem.", claim_id="thm:main")
        child = research.add_claim(
            "lemma", "Helper lemma.", claim_id="lem:help", depends_on=[parent]
        )
        research.set_status(child, "verified")

        tree = app.query_one(ClaimTree)
        tree.research = research
        tree.refresh_claims()
        await pilot.pause()

        # Tally uses glyphs, since "verified"/"verifying" share an initial.
        label = str(tree.root.label)
        assert "2" in label
        assert "1✓" in label and "1○" in label
        assert len(tree.root.children) == 1, "child claim should nest under its parent"
        top = tree.root.children[0]
        assert "thm:main" in str(top.label)
        assert len(top.children) == 1
        assert "lem:help" in str(top.children[0].label)
        assert "verified" in str(top.children[0].label)


async def test_claim_tree_survives_a_dependency_cycle(config):
    """A cycle must neither hang the render nor make claims disappear."""
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        research = ResearchContext("q")
        research.add_claim("lemma", "A.", claim_id="a", depends_on=["b"])
        research.add_claim("lemma", "B.", claim_id="b", depends_on=["a"])
        tree = app.query_one(ClaimTree)
        tree.research = research
        tree.refresh_claims()  # must terminate
        await pilot.pause()

        rendered = str(tree.root.children[0].label) + "".join(
            str(n.label) for n in tree.root.children
        )
        assert tree.root.children, "a cycle must not blank the claim tree"
        # Both claims must be reachable somewhere in the tree.
        all_labels: list[str] = []

        def walk(node) -> None:
            for child in node.children:
                all_labels.append(str(child.label))
                walk(child)

        walk(tree.root)
        assert any("a" in lab for lab in all_labels)
        assert any("b" in lab for lab in all_labels)


async def test_claim_tree_empty_state(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        tree = app.query_one(ClaimTree)
        tree.refresh_claims()
        await pilot.pause()
        assert "none yet" in str(tree.root.children[0].label)


async def test_events_reach_the_transcript_from_a_worker_thread(config):
    """The bus subscriber must marshal off-thread events onto the UI thread."""
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        applied: list[RunEvent] = []
        original = app._apply_event

        def spy(event: RunEvent) -> None:
            applied.append(event)
            original(event)

        app._apply_event = spy

        done = threading.Event()

        def worker() -> None:
            app.bus.emit(RunEvent("aristotle_start", "proving from a thread"))
            done.set()

        threading.Thread(target=worker).start()
        for _ in range(100):
            if done.is_set() and applied:
                break
            await pilot.pause()
            await asyncio.sleep(0.01)

        assert applied, "event emitted on a worker thread never reached the UI"
        assert applied[0].message == "proving from a thread"


async def test_status_bar_tracks_blocking_operations(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        bar = app.query_one(StatusBar)

        app._apply_event(RunEvent("aristotle_start", "x"))
        await pilot.pause()
        assert bar.blocking == "Aristotle proving"
        assert bar.blocking_since > 0

        app._apply_event(RunEvent("aristotle_end", "done"))
        await pilot.pause()
        assert bar.blocking == ""


async def test_status_bar_tracks_role_frames(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        bar = app.query_one(StatusBar)
        app._apply_event(RunEvent("role_start", "task", role="prove_lemma"))
        await pilot.pause()
        assert bar.blocking == "prove_lemma"
        app._apply_event(RunEvent("role_end", "result", role="prove_lemma"))
        await pilot.pause()
        assert bar.blocking == ""


async def test_status_bar_renders_budget(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        bar = app.query_one(StatusBar)
        budget = RunBudget()
        bar.budget = budget
        bar.refresh_status()
        await pilot.pause()
        assert "$" in str(bar.render())


async def test_transcript_ignores_role_iteration_noise(config):
    app = ResearchApp(config)
    async with app.run_test():
        transcript = app.query_one(Transcript)
        before = len(transcript.lines)
        transcript.add_event(RunEvent("role_iter", "iteration 3/20", role="prove_lemma"))
        assert len(transcript.lines) == before


async def test_question_with_brackets_does_not_break_markup(config):
    """Maths questions routinely contain intervals like [0,1]."""
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        app.query_one("Input").value = "/pdf https://x/[weird].pdf"
        await pilot.press("enter")
        await pilot.pause()
        assert app.pending_sources == ["/pdf https://x/[weird].pdf"]

        app.query_one("Input").value = "/bogus [0,1]"
        await pilot.press("enter")
        await pilot.pause()  # must not raise MarkupError

        app._show_sources()
        await pilot.pause()


async def test_transcript_handles_brackets_in_model_text(config):
    """Model output containing console-markup brackets must not break rendering."""
    app = ResearchApp(config)
    async with app.run_test():
        transcript = app.query_one(Transcript)
        transcript.add_event(
            RunEvent("info", "consider the set [0,1] and [bold]not markup[/bold]")
        )  # must not raise


async def test_second_question_while_busy_is_refused(config):
    app = ResearchApp(config)
    async with app.run_test() as pilot:
        app.busy = True
        app.query_one("Input").value = "another question"
        await pilot.press("enter")
        await pilot.pause()
        assert app.run is None, "a second run must not start while one is in flight"
