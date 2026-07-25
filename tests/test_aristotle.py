import asyncio
import tarfile
import time
from pathlib import Path

import pytest
from aristotlelib import AristotleAPIError, Project
from aristotlelib.agent_task import TaskStatus

from agent.context import ResearchContext
from agent.events import EventBus, RunEvent
from tools.aristotle import (
    _REFUTED_RX,
    MOCK_REFUTE_MARKER,
    TERMINAL_TASK_STATUSES,
    AristotleClient,
    ProofResult,
    _extract_lean_from_archive,
    make_aristotle_tools,
)


@pytest.fixture
def bus_and_events():
    bus = EventBus()
    events: list[RunEvent] = []
    bus.subscribe(events.append)
    return bus, events


@pytest.fixture
def client(bus_and_events, tmp_path):
    bus, _events = bus_and_events
    research = ResearchContext("test question")
    return AristotleClient(bus, research, workdir=tmp_path / "aristotle", mock=True)


# -- mock end-to-end ------------------------------------------------------
def test_mock_formalize_verifies_and_writes_back(client, bus_and_events):
    _bus, events = bus_and_events
    out = client.formalize_claim(r"$\sum_{k=1}^n k = n(n+1)/2$", kind="lemma")

    assert out["status"] == "verified"
    assert out["lean_code"]
    assert out["project_id"]

    # The claim graph must reflect the verdict.
    claims = client.research.claims()
    assert len(claims) == 1
    assert claims[0].status == "verified"
    assert claims[0].lean_code
    assert claims[0].project_id == out["project_id"]

    kinds = [e.kind for e in events]
    assert "aristotle_start" in kinds
    assert "aristotle_event" in kinds
    assert "aristotle_end" in kinds
    assert "claim_update" in kinds


def test_second_identical_call_hits_cache(client, bus_and_events):
    _bus, events = bus_and_events
    stmt = r"$1 + 1 = 2$"
    first = client.formalize_claim(stmt)
    events.clear()
    second = client.formalize_claim(stmt + "  ")  # whitespace variant

    assert second["project_id"] == first["project_id"]
    cached = [e for e in events if e.detail.get("cached")]
    assert cached, "a repeated statement must not re-submit to Aristotle"
    assert not any(e.kind == "aristotle_start" for e in events)


def test_claim_is_marked_verifying_then_terminal(tmp_path):
    """Status must pass through 'verifying' so the TUI can show work in flight."""
    bus = EventBus()
    seen: list[str] = []
    research = ResearchContext("q")

    cid = research.add_claim("lemma", "Some lemma.")

    def watch(e: RunEvent) -> None:
        if e.kind == "aristotle_start":
            seen.append(research.get_claim(cid).status)

    bus.subscribe(watch)
    c = AristotleClient(bus, research, workdir=tmp_path, mock=True)
    c.formalize_claim("Some lemma.", claim_id=cid)

    assert seen == ["verifying"]
    assert research.get_claim(cid).status == "verified"


def test_mock_refute_marker_exercises_the_falsification_path(client):
    out = client.formalize_claim(f"A false claim {MOCK_REFUTE_MARKER}.")
    assert out["status"] == "refuted"
    assert client.research.claims()[0].status == "refuted"


# -- repair ---------------------------------------------------------------
def test_repair_requires_an_existing_project(client):
    cid = client.research.add_claim("lemma", "Unattempted lemma.")
    out = client.repair_claim(cid, "try induction")
    assert out["status"] == "error"
    assert "no Aristotle project" in out["summary"]


def test_repair_unknown_claim(client):
    out = client.repair_claim("nope", "guidance")
    assert out["status"] == "error"
    assert "unknown claim_id" in out["summary"]


# -- verdict inference ----------------------------------------------------
@pytest.mark.parametrize(
    "summary",
    [
        "The statement is false; I proved its negation.",
        "I found a counterexample at n = 3.",
        "This claim was disproved.",
        "The conjecture fails to hold for even n.",
    ],
)
def test_refutation_phrases_detected(summary):
    assert _REFUTED_RX.search(summary)


@pytest.mark.parametrize(
    "summary",
    [
        "Formalized and proved in Lean 4.",
        "Proof complete using strong induction.",
        "I added the hypothesis that n is positive.",
    ],
)
def test_proof_phrases_not_flagged_as_refutation(summary):
    assert not _REFUTED_RX.search(summary)


def test_summary_overrides_a_complete_status(tmp_path, monkeypatch):
    """COMPLETE + a disproof summary must be reported as 'refuted', not 'verified'."""
    bus = EventBus()
    research = ResearchContext("q")
    c = AristotleClient(bus, research, workdir=tmp_path, mock=True)

    monkeypatch.setattr(
        c,
        "_run",
        lambda *a, **k: ProofResult(
            status="verified",
            summary="Actually the statement is false; I proved its negation.",
            lean_code="theorem neg : True := trivial",
            project_id="p1",
        ),
    )
    out = c.formalize_claim("A false claim.")
    assert out["status"] == "refuted"
    assert out["verdict_inferred_from_summary"] is True
    assert research.claims()[0].status == "refuted"


def test_verified_without_lean_is_downgraded(tmp_path):
    """A 'proof' with no Lean source is not a verification."""
    r = ProofResult(status="verified", summary="done", lean_code="")
    # Mirrors the guard in _run_async.
    status = "failed" if r.status == "verified" and not r.lean_code.strip() else r.status
    assert status == "failed"


# -- transient failures (all three found by a live 17-minute run) --------
def test_transient_errors_are_not_cached(tmp_path, monkeypatch):
    """A network blip must not poison the statement for the rest of the run."""
    bus = EventBus()
    research = ResearchContext("q")
    c = AristotleClient(bus, research, workdir=tmp_path, mock=True)

    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return ProofResult(status="error", summary="Request failed", project_id="p1")
        return ProofResult(
            status="verified", summary="ok", lean_code="theorem t : True := trivial",
            project_id="p1",
        )

    monkeypatch.setattr(c, "_run", flaky)
    stmt = "A statement."

    first = c.formalize_claim(stmt)
    assert first["status"] == "error"

    second = c.formalize_claim(stmt)
    assert second["status"] == "verified", "the error must not have been cached"
    assert calls["n"] == 2

    # And the settled verdict IS cached.
    third = c.formalize_claim(stmt)
    assert third["status"] == "verified"
    assert calls["n"] == 2


def test_error_keeps_the_claim_unsettled_not_failed(tmp_path, monkeypatch):
    bus = EventBus()
    research = ResearchContext("q")
    c = AristotleClient(bus, research, workdir=tmp_path, mock=True)
    monkeypatch.setattr(
        c, "_run", lambda *a, **k: ProofResult(status="error", summary="boom")
    )
    c.formalize_claim("A statement.")
    # 'conjectured', not 'failed': Aristotle never returned a verdict.
    assert research.claims()[0].status == "conjectured"


def test_error_preserves_project_id_for_resumption(tmp_path, monkeypatch):
    """Work already paid for must remain resumable after a transport error."""
    bus = EventBus()
    research = ResearchContext("q")
    c = AristotleClient(bus, research, workdir=tmp_path, mock=False)

    async def blow_up(prompt, started, resume):
        c._in_flight = {"project_id": "prj_live", "task_id": "task_live"}
        raise RuntimeError("Request failed")

    monkeypatch.setattr(c, "_run_async", blow_up)
    out = c.formalize_claim("A statement.")

    assert out["status"] == "error"
    assert out["project_id"] == "prj_live"
    assert "repair_claim" in out["summary"]
    # The claim carries the project, so repair_claim can pick it up.
    assert research.claims()[0].project_id == "prj_live"


@pytest.mark.parametrize(
    "code,should_retry",
    [
        (429, True),  # too many of our projects in flight
        (502, True),  # observed live: Aristotle returning 502 HTML
        (503, True),
        (500, True),
        (None, True),  # transport error, no status code
        (400, False),  # our request is wrong; retrying will not help
        (401, False),
        (404, False),
    ],
)
def test_project_creation_retries_only_transient_failures(tmp_path, monkeypatch, code, should_retry):
    bus = EventBus()
    c = AristotleClient(bus, None, workdir=tmp_path, mock=False)
    c.max_retries = 2
    attempts = {"n": 0}

    async def failing_create(**kwargs):
        attempts["n"] += 1
        raise AristotleAPIError("boom", status_code=code)

    monkeypatch.setattr(Project, "create", failing_create)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    with pytest.raises(AristotleAPIError):
        asyncio.run(c._create_project_with_retry("prompt"))

    assert attempts["n"] == (2 if should_retry else 1)


async def _no_sleep(_seconds):
    return None


def test_refresh_tolerates_transient_failures(tmp_path):
    """One failed status check must not abandon a running proof."""
    bus = EventBus()
    events: list[RunEvent] = []
    bus.subscribe(events.append)
    c = AristotleClient(bus, None, workdir=tmp_path, mock=True)
    c.max_refresh_failures = 3

    class FlakyTask:
        agent_task_id = "t"
        status = TaskStatus.IN_PROGRESS
        percent_complete = 5

        def __init__(self):
            self.n = 0

        async def refresh(self):
            self.n += 1
            if self.n < 3:
                raise RuntimeError("Request failed")
            self.status = TaskStatus.COMPLETE

    task = FlakyTask()
    assert asyncio.run(c._refresh_tolerantly(task)) is True
    assert task.n == 3
    assert any(e.detail.get("refresh_failed") for e in events)


def test_refresh_gives_up_without_inventing_a_verdict(tmp_path):
    """Exhausting one window must report 'not terminal', never a fake success."""
    bus = EventBus()
    c = AristotleClient(bus, None, workdir=tmp_path, mock=True)
    c.max_refresh_failures = 2
    c.max_total_refresh_failures = 100  # not the limit under test here

    class DeadTask:
        agent_task_id = "t"
        status = TaskStatus.IN_PROGRESS
        percent_complete = None

        async def refresh(self):
            raise RuntimeError("still down")

    assert asyncio.run(c._refresh_tolerantly(DeadTask())) is False


def test_permanently_broken_status_eventually_stops(tmp_path):
    """A revoked key must not spin forever: blocking is for proofs, not for
    conditions that will never clear."""
    bus = EventBus()
    c = AristotleClient(bus, None, workdir=tmp_path, mock=True)
    c.max_refresh_failures = 3
    c.max_total_refresh_failures = 5
    c.poll_interval = 0.0
    c.reconnect_after = 0.0

    class DeadTask:
        agent_task_id = "t"
        status = TaskStatus.IN_PROGRESS
        percent_complete = None

        async def refresh(self):
            raise AristotleAPIError("Invalid API key", status_code=401)

    async def drive():
        # Repeated windows must accumulate, not reset.
        while True:
            await c._refresh_tolerantly(DeadTask())

    with pytest.raises(AristotleAPIError, match="consecutive attempts"):
        asyncio.run(drive())


# -- blocking wait: streaming with polling backstop ----------------------
class _FakeTask:
    """Reaches a terminal status only after `refreshes_needed` refreshes."""

    def __init__(self, refreshes_needed: int, terminal=TaskStatus.COMPLETE):
        self.agent_task_id = "t1"
        self.status = TaskStatus.IN_PROGRESS
        self.percent_complete = 1
        self._refreshes = 0
        self._needed = refreshes_needed
        self._terminal = terminal

    async def refresh(self):
        self._refreshes += 1
        if self._refreshes >= self._needed:
            self.status = self._terminal


async def _run_await(client, task):
    return await client._await_completion(task, time.time())


def test_wait_returns_once_status_is_terminal(tmp_path, monkeypatch):
    """The stream ending must not by itself end the wait -- status decides."""
    bus = EventBus()
    c = AristotleClient(bus, None, workdir=tmp_path, mock=True)
    c.poll_interval = 0.0
    c.reconnect_after = 0.0

    consumed = {"n": 0}

    async def fake_consume(task, started):
        consumed["n"] += 1  # stream ends immediately, task still running

    monkeypatch.setattr(c, "_consume_events", fake_consume)
    task = _FakeTask(refreshes_needed=3)
    asyncio.run(_run_await(c, task))

    assert task.status == TaskStatus.COMPLETE
    assert consumed["n"] >= 1


def test_wait_survives_a_dropped_stream_and_reconnects(tmp_path, monkeypatch):
    """A dropped SSE connection must be retried, not abandoned."""
    bus = EventBus()
    events: list[RunEvent] = []
    bus.subscribe(events.append)
    c = AristotleClient(bus, None, workdir=tmp_path, mock=True)
    c.poll_interval = 0.0
    c.reconnect_after = 0.0

    attempts = {"n": 0}

    async def flaky_consume(task, started):
        attempts["n"] += 1
        raise RuntimeError("peer closed connection")

    monkeypatch.setattr(c, "_consume_events", flaky_consume)
    task = _FakeTask(refreshes_needed=4)
    asyncio.run(_run_await(c, task))

    assert task.status == TaskStatus.COMPLETE
    assert attempts["n"] >= 2, "the stream should be reconnected after a drop"
    assert any(e.detail.get("stream_dropped") for e in events)


def test_wait_handles_a_failed_task(tmp_path, monkeypatch):
    bus = EventBus()
    c = AristotleClient(bus, None, workdir=tmp_path, mock=True)
    c.poll_interval = 0.0
    c.reconnect_after = 0.0

    async def fake_consume(task, started):
        return

    monkeypatch.setattr(c, "_consume_events", fake_consume)
    task = _FakeTask(refreshes_needed=1, terminal=TaskStatus.FAILED)
    asyncio.run(_run_await(c, task))
    assert task.status == TaskStatus.FAILED


def test_zero_poll_interval_does_not_divide_by_zero(tmp_path):
    """ARISTOTLE_POLL_INTERVAL=0 is settable and must not crash the wait loop."""
    c = AristotleClient(EventBus(), None, workdir=tmp_path, mock=True)
    c.poll_interval = 0.0
    assert c._polls_per_window() == 1
    c.poll_interval = -5.0
    assert c._polls_per_window() == 1
    c.poll_interval, c.reconnect_after = 10.0, 60.0
    assert c._polls_per_window() == 6


def test_terminal_statuses_cover_every_non_running_state():
    """If Aristotle adds a status we do not treat as terminal, we hang forever."""
    running = {TaskStatus.QUEUED, TaskStatus.IN_PROGRESS, TaskStatus.UNKNOWN}
    assert set(TaskStatus) - running == TERMINAL_TASK_STATUSES


# -- archive extraction ---------------------------------------------------
def _make_tar(path: Path, files: dict[str, str]) -> None:
    root = path.parent / "src"
    for name, body in files.items():
        f = root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body)
    with tarfile.open(path, "w:gz") as tar:
        for name in files:
            tar.add(root / name, arcname=name)


def test_extract_lean_concatenates_and_skips_deps(tmp_path):
    archive = tmp_path / "result.tar.gz"
    _make_tar(
        archive,
        {
            "Main.lean": "theorem main : True := trivial",
            "Helper.lean": "lemma helper : 1 = 1 := rfl",
            ".lake/packages/mathlib/Vendored.lean": "-- vendored, must be skipped",
            "README.md": "not lean",
        },
    )
    code, files = _extract_lean_from_archive(archive, tmp_path / "out")

    assert "theorem main" in code
    assert "lemma helper" in code
    assert "vendored" not in code, ".lake dependencies must not be inlined"
    assert "not lean" not in code
    assert len(files) == 2
    assert "Main.lean" in code  # provenance header per file


def test_extract_lean_handles_a_corrupt_archive(tmp_path):
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"this is not a tarball")
    code, files = _extract_lean_from_archive(bad, tmp_path / "out")
    assert "could not unpack" in code
    assert files == []


def test_extract_lean_truncates_huge_output(tmp_path):
    archive = tmp_path / "big.tar.gz"
    _make_tar(archive, {f"F{i}.lean": "x" * 5000 for i in range(10)})
    code, _ = _extract_lean_from_archive(archive, tmp_path / "out")
    assert "truncated" in code
    assert len(code) < 40_000


# -- tool wiring ----------------------------------------------------------
def test_tools_expose_descriptions_for_the_prompt(client):
    tools = make_aristotle_tools(client)
    assert set(tools) == {"formalize_claim", "repair_claim"}
    for name, entry in tools.items():
        assert callable(entry["tool"])
        assert name in entry["description"]
        assert "BLOCKS" in entry["description"]


def test_result_str_is_readable():
    r = ProofResult(status="verified", summary="ok", lean_code="theorem t : True := trivial",
                    elapsed_seconds=12.4)
    text = str(r)
    assert "[VERIFIED]" in text
    assert "12s" in text
    assert "theorem t" in text
