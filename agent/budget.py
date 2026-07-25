"""Run-wide cost accounting.

``rlms`` aggregates usage only through its own ``_subcall``. Our typed roles are
separately-constructed ``RLM`` instances, so their usage never reaches the root's
``UsageSummary``. ``RunBudget`` is the shared accumulator that closes that gap:
every role records its child's usage here, and reads ``remaining()`` to cap what
it hands down as the child's ``max_budget``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from rlm.core.types import UsageSummary


@dataclass(slots=True)
class BudgetTotals:
    cost: float
    input_tokens: int
    output_tokens: int
    calls: int

    def __str__(self) -> str:
        return (
            f"${self.cost:.4f} | {self.input_tokens:,} in / "
            f"{self.output_tokens:,} out | {self.calls} calls"
        )


class BudgetExceeded(RuntimeError):
    """Raised when a role tries to start with no budget left."""


class RunBudget:
    """Thread-safe cost accumulator for a whole call tree."""

    def __init__(self, max_budget: float | None = None) -> None:
        self.max_budget = max_budget
        self._cost = 0.0
        self._input_tokens = 0
        self._output_tokens = 0
        self._calls = 0
        self._lock = threading.Lock()

    def record(self, usage: UsageSummary | None) -> None:
        if usage is None:
            return
        # These are properties on rlm's UsageSummary, not methods.
        with self._lock:
            self._cost += usage.total_cost or 0.0
            self._input_tokens += usage.total_input_tokens or 0
            self._output_tokens += usage.total_output_tokens or 0
            self._calls += sum(
                m.total_calls for m in usage.model_usage_summaries.values()
            )

    def remaining(self) -> float | None:
        """Budget left for a child, or None when uncapped."""
        if self.max_budget is None:
            return None
        with self._lock:
            return max(0.0, self.max_budget - self._cost)

    def check(self) -> None:
        """Raise if there is nothing left to spend."""
        remaining = self.remaining()
        if remaining is not None and remaining <= 0.0:
            raise BudgetExceeded(
                f"run budget of ${self.max_budget:.2f} is exhausted"
            )

    def totals(self) -> BudgetTotals:
        with self._lock:
            return BudgetTotals(
                cost=self._cost,
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                calls=self._calls,
            )
