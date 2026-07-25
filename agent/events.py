"""Run events.

Nothing in the agent talks to the UI directly; it emits ``RunEvent``s onto an
``EventBus``. The TUI subscribes and marshals onto its own thread. A headless
run subscribes a printer, or nothing at all.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

EventKind = Literal[
    "run_start",
    "run_end",
    "iteration",  # root RLM advanced an iteration
    "role_start",  # a typed subagent began
    "role_iter",
    "role_end",
    "aristotle_start",  # a blocking Aristotle project was created
    "aristotle_event",  # an SSE event from Aristotle (THINKING/PROVING/...)
    "aristotle_end",
    "claim_update",  # a Claim was added or changed status
    "tool",  # a plain tool call (loogle, arxiv, sandbox, ...)
    "error",
    "info",
]


@dataclass(slots=True)
class RunEvent:
    kind: EventKind
    message: str = ""
    role: str | None = None
    depth: int = 0
    detail: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


Subscriber = Callable[[RunEvent], None]


class EventBus:
    """Fan-out for run events.

    Emission must never break the run: a subscriber that raises is dropped from
    the notification for that event rather than propagating into agent code.
    """

    def __init__(self) -> None:
        self._subs: list[Subscriber] = []
        self._lock = threading.Lock()

    def subscribe(self, fn: Subscriber) -> Subscriber:
        with self._lock:
            self._subs.append(fn)
        return fn

    def unsubscribe(self, fn: Subscriber) -> None:
        with self._lock:
            if fn in self._subs:
                self._subs.remove(fn)

    def emit(self, event: RunEvent) -> None:
        with self._lock:
            subs = list(self._subs)
        for fn in subs:
            try:
                fn(event)
            except Exception:  # noqa: BLE001 - a bad subscriber must not kill the run
                pass

    # Convenience emitters ------------------------------------------------
    def info(self, message: str, **detail: Any) -> None:
        self.emit(RunEvent("info", message, detail=detail))

    def error(self, message: str, **detail: Any) -> None:
        self.emit(RunEvent("error", message, detail=detail))

    def tool(self, name: str, message: str = "", **detail: Any) -> None:
        self.emit(RunEvent("tool", message or name, detail={"tool": name, **detail}))
