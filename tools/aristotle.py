"""Blocking Aristotle autoformalization.

``aristotlelib`` is project-based and entirely async; the RLM REPL is sync. This
module is the bridge. Each public entry point runs an ``asyncio`` loop to
completion and returns a plain dict, so from the agent's point of view a call to
Aristotle is an ordinary blocking function that returns a verdict.

Blocking is deliberate (see the plan): a proof is not something the agent should
continue past. To keep the wait from being opaque, the underlying coroutine
consumes Aristotle's SSE event stream and republishes each event onto the
``EventBus``, so the TUI shows THINKING/PROVING/RUNNING_LEAN in real time while
the agent is parked.

Because a task can legitimately run for hours, there is no timeout. See "Known
limitations" in the plan.
"""

from __future__ import annotations

import asyncio
import os
import re
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aristotlelib import (
    AgentQuestionsSetting,
    AristotleAPIError,
    AristotleRequestClient,
    Event,
    FollowUpMode,
    Project,
)
from aristotlelib.agent_task import AgentTask, TaskStatus

from agent.context import ResearchContext, normalize_statement
from agent.events import EventBus, RunEvent

# Statuses that mean Aristotle has stopped working on the task.
TERMINAL_TASK_STATUSES = frozenset(
    {
        TaskStatus.COMPLETE,
        TaskStatus.COMPLETE_WITH_ERRORS,
        TaskStatus.OUT_OF_BUDGET,
        TaskStatus.FAILED,
        TaskStatus.CANCELED,
    }
)

# Phrases in Aristotle's own summary that indicate it settled the statement the
# other way. The verdict is a hint only -- `summary` is always returned verbatim
# so the agent can read Aristotle's actual words rather than trust this regex.
_REFUTED_RX = re.compile(
    r"\b(disprov\w*|refut\w*|counter-?example|is false|not true|negation "
    r"(?:is|was) prov\w*|fails to hold)\b",
    re.IGNORECASE,
)

MAX_LEAN_CHARS = 20_000

# Put this in a statement to make mock mode return "refuted" instead of
# "verified"; lets the falsification path be exercised without an API key.
MOCK_REFUTE_MARKER = "[[MOCK_REFUTE]]"


@dataclass
class ProofResult:
    """Outcome of one Aristotle project, in a shape stable across API changes."""

    status: str  # verified | refuted | failed | error
    summary: str = ""
    lean_code: str = ""
    project_id: str | None = None
    task_id: str | None = None
    task_status: str = ""
    elapsed_seconds: float = 0.0
    files_path: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "summary": self.summary,
            "lean_code": self.lean_code,
            "project_id": self.project_id,
            "task_id": self.task_id,
            "task_status": self.task_status,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "files_path": self.files_path,
            **self.detail,
        }

    def __str__(self) -> str:
        head = f"[{self.status.upper()}] after {self.elapsed_seconds:.0f}s"
        parts = [head]
        if self.summary:
            parts.append(f"Aristotle says: {self.summary}")
        if self.lean_code:
            parts.append(f"Lean ({len(self.lean_code)} chars):\n{self.lean_code}")
        return "\n".join(parts)


def _extract_lean_from_archive(archive: Path, dest_dir: Path) -> tuple[str, list[Path]]:
    """Unpack Aristotle's result tarball and concatenate its .lean sources."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive) as tar:
            # filter="data" (3.12+) blocks absolute paths, .. traversal, and
            # special files -- we are unpacking a remote archive.
            tar.extractall(dest_dir, filter="data")
    except (tarfile.TarError, OSError) as exc:
        return f"-- could not unpack result archive: {exc}", []

    lean_files = sorted(
        p
        for p in dest_dir.rglob("*.lean")
        # Skip vendored dependencies; we only want Aristotle's own output.
        if ".lake" not in p.parts and "lakefile" not in p.name.lower()
    )
    chunks: list[str] = []
    total = 0
    for path in lean_files:
        try:
            body = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not body:
            continue
        rel = path.relative_to(dest_dir)
        chunk = f"-- ==== {rel} ====\n{body}"
        total += len(chunk)
        if total > MAX_LEAN_CHARS:
            chunks.append(f"-- (further Lean files truncated at {MAX_LEAN_CHARS} chars)")
            break
        chunks.append(chunk)
    return "\n\n".join(chunks), lean_files


class AristotleClient:
    """Sync facade over the async, project-based Aristotle API."""

    def __init__(
        self,
        bus: EventBus,
        research: ResearchContext | None = None,
        workdir: Path | str = "runs/aristotle",
        *,
        api_key: str | None = None,
        mock: bool | None = None,
        refresh_interval: float = 20.0,
        poll_interval: float = 10.0,
        reconnect_after: float = 60.0,
        max_retries: int = 3,
        max_refresh_failures: int = 5,
        max_total_refresh_failures: int = 30,
    ) -> None:
        self.bus = bus
        self.research = research
        self.workdir = Path(workdir)
        self.refresh_interval = refresh_interval
        self.poll_interval = poll_interval
        # How long to poll after an SSE drop before reconnecting the stream.
        self.reconnect_after = reconnect_after
        self.max_retries = max_retries
        # Consecutive tolerated failures of a single status check...
        self.max_refresh_failures = max_refresh_failures
        # ...and across windows, after which we stop rather than spin forever
        # on something that will never recover.
        self.max_total_refresh_failures = max_total_refresh_failures
        self._consecutive_refresh_failures = 0
        # Set while a project is in flight so the error path can still report
        # the project id, which is what makes the work resumable.
        self._in_flight: dict[str, str | None] = {}

        if api_key:
            os.environ["ARISTOTLE_API_KEY"] = api_key
        # Mock mode lets the whole pipeline be exercised without an API key.
        self.mock = (
            mock
            if mock is not None
            else os.environ.get("ARISTOTLE_MOCK", "").lower() in {"1", "true", "yes"}
        )

        self._cache: dict[str, ProofResult] = {}
        self._cache_lock = threading.Lock()

    # -- public, blocking entry points ------------------------------------
    def formalize_claim(
        self,
        statement_latex: str,
        kind: str = "theorem",
        context_hint: str = "",
        claim_id: str | None = None,
    ) -> dict[str, Any]:
        """Formalize a LaTeX statement in Lean 4 and prove or disprove it.

        Blocks until Aristotle finishes. Returns a dict with ``status``
        (verified/refuted/failed/error), ``summary``, ``lean_code``, and
        ``project_id``.
        """
        key = normalize_statement(statement_latex)
        with self._cache_lock:
            hit = self._cache.get(key)
        if hit is not None:
            self.bus.emit(
                RunEvent(
                    "aristotle_end",
                    f"cache hit: {hit.status}",
                    detail={"cached": True, "status": hit.status},
                )
            )
            return hit.to_dict()

        if claim_id is None and self.research is not None:
            claim_id = self.research.add_claim(kind, statement_latex, provenance="aristotle")
        if claim_id and self.research is not None:
            self.research.set_status(claim_id, "verifying")

        prompt = self._build_prompt(statement_latex, kind, context_hint)
        result = self._run(prompt)

        # Aristotle can complete successfully having settled the statement the
        # other way; trust its summary over our request.
        if result.status == "verified" and _REFUTED_RX.search(result.summary):
            result.status = "refuted"
            result.detail["verdict_inferred_from_summary"] = True

        self._writeback(claim_id, result)
        # Only cache settled verdicts. Caching a transient network failure
        # would poison every later attempt at the same statement for the rest
        # of the run -- observed live, where one blip turned into a permanent
        # "cache hit: error".
        if result.status in {"verified", "refuted", "failed"}:
            with self._cache_lock:
                self._cache[key] = result
        return result.to_dict()

    def repair_claim(self, claim_id: str, guidance: str) -> dict[str, Any]:
        """Resume a previous Aristotle project with new guidance.

        Cheaper and more effective than starting over: Aristotle keeps the Lean
        project it already built. Requires the claim to carry a ``project_id``.
        """
        if self.research is None:
            return {"status": "error", "summary": "no research context bound"}
        claim = self.research.get_claim(claim_id)
        if claim is None:
            return {"status": "error", "summary": f"unknown claim_id {claim_id!r}"}
        if not claim.project_id:
            return {
                "status": "error",
                "summary": (
                    f"claim {claim_id} has no Aristotle project to resume; "
                    "call formalize_claim first"
                ),
            }

        self.research.set_status(claim_id, "verifying")
        result = self._run(guidance, resume_project_id=claim.project_id)
        if result.status == "verified" and _REFUTED_RX.search(result.summary):
            result.status = "refuted"
        self._writeback(claim_id, result)
        # A repair changes the verdict, so drop any cached result for it.
        with self._cache_lock:
            self._cache.pop(normalize_statement(claim.statement_latex), None)
        return result.to_dict()

    # -- prompt -----------------------------------------------------------
    @staticmethod
    def _build_prompt(statement_latex: str, kind: str, context_hint: str) -> str:
        parts = [
            f"Formalize the following {kind} in Lean 4 and prove it.",
            "",
            "Statement (LaTeX):",
            statement_latex.strip(),
            "",
            "Requirements:",
            "- State the formal version faithfully; do not weaken the statement "
            "to make it easier to prove.",
            "- If the statement as written is FALSE, say so explicitly in your "
            "summary and prove its negation instead.",
            "- If you must add hypotheses to make it provable, state exactly "
            "which ones you added.",
        ]
        if context_hint.strip():
            parts += ["", "Relevant context and definitions:", context_hint.strip()]
        return "\n".join(parts)

    # -- writeback --------------------------------------------------------
    def _writeback(self, claim_id: str | None, result: ProofResult) -> None:
        if not claim_id or self.research is None:
            return
        status_map = {
            "verified": "verified",
            "refuted": "refuted",
            "failed": "failed",
            # An infrastructure error is not a verdict: Aristotle never said
            # it could not prove this. Return the claim to 'conjectured' so it
            # reads as untried rather than as attempted-and-given-up. Both
            # still block submission, so the safety property is unaffected.
            "error": "conjectured",
        }
        self.research.set_status(
            claim_id,
            status_map.get(result.status, "failed"),  # type: ignore[arg-type]
            note=result.summary[:500],
            lean_code=result.lean_code or None,
            project_id=result.project_id,
            task_id=result.task_id,
        )
        self.bus.emit(
            RunEvent(
                "claim_update",
                f"{claim_id}: {result.status}",
                detail={"claim_id": claim_id, "status": result.status},
            )
        )

    # -- the blocking bridge ----------------------------------------------
    def _run(self, prompt: str, resume_project_id: str | None = None) -> ProofResult:
        if self.mock:
            return self._mock_run(prompt)
        started = time.time()
        self._in_flight = {}
        try:
            return asyncio.run(self._run_async(prompt, started, resume_project_id))
        except Exception as exc:  # noqa: BLE001 - never let a tool kill the run
            # Keep whatever ids we reached: an error after a project was created
            # still leaves real work on Aristotle's side, and repair_claim can
            # resume it rather than starting from scratch.
            project_id = self._in_flight.get("project_id")
            hint = (
                f" The project is still on Aristotle as {project_id}; "
                "use repair_claim to resume it rather than resubmitting."
                if project_id
                else ""
            )
            self.bus.emit(RunEvent("error", f"Aristotle call failed: {exc}"))
            return ProofResult(
                status="error",
                summary=f"{type(exc).__name__}: {exc}.{hint}",
                project_id=project_id,
                task_id=self._in_flight.get("task_id"),
                elapsed_seconds=time.time() - started,
                detail={"status_code": getattr(exc, "status_code", None)},
            )

    async def _run_async(
        self, prompt: str, started: float, resume_project_id: str | None
    ) -> ProofResult:
        if resume_project_id:
            project = await Project.from_id(resume_project_id)
            task = await project.ask(
                prompt,
                mode=FollowUpMode.INSTRUCT,
                agent_questions_setting=AgentQuestionsSetting.DISABLED,
            )
        else:
            project = await self._create_project_with_retry(prompt)
            task = await self._first_task(project)

        self._in_flight = {
            "project_id": project.project_id,
            "task_id": task.agent_task_id,
        }
        self.bus.emit(
            RunEvent(
                "aristotle_start",
                prompt.splitlines()[0][:120],
                detail={
                    "project_id": project.project_id,
                    "task_id": task.agent_task_id,
                    "resumed": bool(resume_project_id),
                },
            )
        )

        await self._await_completion(task, started)

        elapsed = time.time() - started
        summary = (task.output_summary or "").strip()
        lean_code, files_path = await self._fetch_lean(project)

        status = {
            TaskStatus.COMPLETE: "verified",
            TaskStatus.COMPLETE_WITH_ERRORS: "failed",
            TaskStatus.OUT_OF_BUDGET: "failed",
            TaskStatus.FAILED: "error",
            TaskStatus.CANCELED: "error",
        }.get(task.status, "failed")

        # A "verified" verdict with no Lean to show is not a verification.
        if status == "verified" and not lean_code.strip():
            status = "failed"
            summary = (summary + "\n(no Lean source returned by Aristotle)").strip()

        result = ProofResult(
            status=status,
            summary=summary,
            lean_code=lean_code,
            project_id=project.project_id,
            task_id=task.agent_task_id,
            task_status=task.status.name,
            elapsed_seconds=elapsed,
            files_path=str(files_path) if files_path else None,
        )
        self.bus.emit(
            RunEvent(
                "aristotle_end",
                f"{task.status.name} in {elapsed:.0f}s",
                detail={
                    "project_id": project.project_id,
                    "status": status,
                    "task_status": task.status.name,
                },
            )
        )
        return result

    async def _create_project_with_retry(self, prompt: str) -> Project:
        """Create a project, retrying the transient failures.

        429 means too many of our projects are in flight. 5xx and bare
        transport errors mean Aristotle is having a moment -- both observed
        live. Neither says anything about the statement, so neither should
        surface to the agent as a verdict.
        """
        delay = 15.0
        for attempt in range(self.max_retries):
            try:
                return await Project.create(
                    prompt=prompt,
                    agent_questions_setting=AgentQuestionsSetting.DISABLED,
                )
            except AristotleAPIError as exc:
                code = exc.status_code
                transient = code == 429 or (code is not None and 500 <= code < 600)
                # status_code is None for transport-level failures (connection
                # reset, incomplete body), which are transient too.
                if code is None:
                    transient = True
                if not transient or attempt == self.max_retries - 1:
                    raise
                reason = f"HTTP {code}" if code else "transport error"
                self.bus.emit(
                    RunEvent(
                        "info",
                        f"Aristotle unavailable ({reason}), retrying in {delay:.0f}s",
                        detail={"attempt": attempt + 1, "status_code": code},
                    )
                )
                await asyncio.sleep(delay)
                delay *= 2
        raise AristotleAPIError("exhausted retries creating project")

    async def _first_task(self, project: Project) -> AgentTask:
        """The task started by project creation may not be listed instantly."""
        for _ in range(10):
            tasks, _key = await project.get_tasks(limit=1)
            if tasks:
                return tasks[0]
            await asyncio.sleep(2.0)
        raise AristotleAPIError(
            f"project {project.project_id} started no task"
        )

    async def _refresh_tolerantly(self, task: AgentTask) -> bool:
        """Refresh task status, absorbing transient network failures.

        Observed live: a single ``httpx`` RequestError during a routine refresh
        used to propagate out and abandon a proof that had been running for
        seventeen minutes. Aristotle was still working; only our polling
        connection had blipped. Since the run is explicitly meant never to
        discard work Aristotle has already paid for, a refresh failure must not
        be fatal -- we keep polling and try again.

        Returns True if the status is now known to be terminal.
        """
        for attempt in range(self.max_refresh_failures):
            try:
                await task.refresh()
                self._consecutive_refresh_failures = 0
                return task.status in TERMINAL_TASK_STATUSES
            except Exception as exc:  # noqa: BLE001 - transient by assumption
                self._consecutive_refresh_failures += 1
                # Blocking forever is right for a proof that is still running;
                # it is wrong for a condition that will never clear (a revoked
                # key, a deleted task). Bound the unrecoverable case.
                if self._consecutive_refresh_failures >= self.max_total_refresh_failures:
                    raise AristotleAPIError(
                        f"status unreadable after "
                        f"{self._consecutive_refresh_failures} consecutive attempts; "
                        f"last error: {exc}"
                    ) from exc
                self.bus.emit(
                    RunEvent(
                        "info",
                        f"Aristotle status check failed ({exc}); "
                        f"retrying ({attempt + 1}/{self.max_refresh_failures})",
                        detail={"refresh_failed": True},
                    )
                )
                await asyncio.sleep(min(30.0, 2.0 * (attempt + 1)))
        # Every attempt in this window failed; report not-terminal so the
        # caller keeps waiting rather than inventing a verdict.
        return False

    def _polls_per_window(self) -> int:
        """How many polls fit in one reconnect window.

        Guards a zero or negative poll interval, which is settable via
        ARISTOTLE_POLL_INTERVAL and would otherwise divide by zero.
        """
        if self.poll_interval <= 0:
            return 1
        return max(1, int(self.reconnect_after / self.poll_interval))

    async def _await_completion(self, task: AgentTask, started: float) -> None:
        """Block until the task reaches a terminal status.

        The SSE event stream is the primary channel: it is what makes a long
        proof legible in the TUI. Observed in practice, that stream can go
        quiet and then drop mid-task (``peer closed connection``) while the
        proof is still running, so this alternates between streaming and
        polling: consume events until the stream ends, check status, and if
        the task is still going, poll for a bit and then reconnect.

        Polling alone is the correctness backstop -- it is what guarantees we
        never return a non-terminal verdict just because a socket died.
        """
        while True:
            try:
                await self._consume_events(task, started)
            except Exception as exc:  # noqa: BLE001 - SSE is best-effort
                self.bus.emit(
                    RunEvent(
                        "info",
                        f"Aristotle event stream dropped ({exc}); polling",
                        detail={"stream_dropped": True},
                    )
                )

            if await self._refresh_tolerantly(task):
                return

            # Poll for one reconnect window, then try streaming again.
            for _ in range(self._polls_per_window()):
                await asyncio.sleep(self.poll_interval)
                if await self._refresh_tolerantly(task):
                    return
                self.bus.emit(
                    RunEvent(
                        "aristotle_event",
                        f"{task.status.name} {task.percent_complete or 0}%",
                        detail={
                            "percent": task.percent_complete,
                            "elapsed": time.time() - started,
                            "polling": True,
                        },
                    )
                )

    async def _consume_events(self, task: AgentTask, started: float) -> None:
        """Republish Aristotle's SSE events onto the bus until the stream ends."""
        last_refresh = 0.0
        async with AristotleRequestClient() as client:
            async for raw in client.stream_sse(f"/task/{task.agent_task_id}/events-stream"):
                try:
                    event = Event.model_validate(raw)
                except Exception:  # noqa: BLE001 - ignore malformed frames
                    continue

                text = (event.explanation or event.file_path or event.content or "").strip()
                self.bus.emit(
                    RunEvent(
                        "aristotle_event",
                        f"{event.event_type.name}: {text[:160]}" if text else event.event_type.name,
                        detail={
                            "event_type": event.event_type.name,
                            "percent": task.percent_complete,
                            "elapsed": time.time() - started,
                        },
                    )
                )

                now = time.time()
                if now - last_refresh >= self.refresh_interval:
                    await task.refresh()
                    last_refresh = now
                    if task.status in TERMINAL_TASK_STATUSES:
                        return

    async def _fetch_lean(self, project: Project) -> tuple[str, Path | None]:
        """Download and unpack the result archive to recover .lean sources."""
        out_dir = self.workdir / project.project_id
        out_dir.mkdir(parents=True, exist_ok=True)
        archive = out_dir / "result.tar.gz"
        try:
            await project.get_files(archive)
        except AristotleAPIError as exc:
            return f"-- no files from Aristotle: {exc}", None
        except Exception as exc:  # noqa: BLE001
            return f"-- could not download result: {exc}", None

        lean_code, lean_files = _extract_lean_from_archive(archive, out_dir / "extracted")
        return lean_code, (out_dir if lean_files else None)

    # -- mock -------------------------------------------------------------
    def _mock_run(self, prompt: str) -> ProofResult:
        """Deterministic stand-in so the pipeline runs without an API key."""
        time.sleep(0.05)
        pid = f"mock-{abs(hash(prompt)) % 10**8}"
        self.bus.emit(
            RunEvent("aristotle_start", prompt.splitlines()[0][:120], detail={"project_id": pid})
        )
        for phase in ("THINKING", "EDITING_FILE", "RUNNING_LEAN", "FINISHED"):
            self.bus.emit(RunEvent("aristotle_event", phase, detail={"event_type": phase}))

        # Deterministic and explicit: a statement carrying the marker comes back
        # refuted, everything else verified. Tests that need other verdicts
        # patch _run directly rather than relying on prompt heuristics here.
        if MOCK_REFUTE_MARKER in prompt:
            status, summary = "refuted", "Mock: the statement is false; negation proved."
        else:
            status, summary = "verified", "Mock: formalized and proved in Lean 4."
        result = ProofResult(
            status=status,
            summary=summary,
            lean_code="-- mock Lean output\ntheorem mock : True := trivial",
            project_id=pid,
            task_id=f"{pid}-task",
            task_status="COMPLETE",
            elapsed_seconds=0.05,
        )
        self.bus.emit(RunEvent("aristotle_end", f"mock {status}", detail={"status": status}))
        return result


def make_aristotle_tools(client: AristotleClient) -> dict[str, Any]:
    """Tool entries for injection into an RLM REPL, with model-facing docs."""
    return {
        "formalize_claim": {
            "tool": client.formalize_claim,
            "description": (
                "formalize_claim(statement_latex: str, kind: str = 'theorem', "
                "context_hint: str = '') -> dict. Send a LaTeX statement to Aristotle, "
                "which formalizes it in Lean 4 and proves or disproves it. BLOCKS until "
                "Aristotle finishes (can take minutes). Returns "
                "{'status': 'verified'|'refuted'|'failed'|'error', 'summary': str, "
                "'lean_code': str, 'project_id': str}. Always read 'summary' -- Aristotle "
                "reports there if it added hypotheses or settled the statement the other way. "
                "Results are cached per statement, so re-calling with the same statement is free."
            ),
        },
        "repair_claim": {
            "tool": client.repair_claim,
            "description": (
                "repair_claim(claim_id: str, guidance: str) -> dict. Resume the existing "
                "Aristotle project for a claim that came back 'failed', giving new guidance "
                "(a missing lemma, a corrected statement, a suggested tactic). Keeps the Lean "
                "project already built, so prefer this over calling formalize_claim again. "
                "BLOCKS. Same return shape as formalize_claim."
            ),
        },
    }
