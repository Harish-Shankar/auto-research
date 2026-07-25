"""Cheap falsification before expensive formalization.

An Aristotle call costs minutes; a brute-force sweep over small cases costs
milliseconds. These helpers exist so the agent can kill a false conjecture
before paying for a proof attempt.

The RLM REPL is already Python, so the model *could* write these loops inline.
They are provided as tools because the bookkeeping the model gets wrong when it
improvises is exactly what matters here: bounding the search, surviving
exceptions raised by the predicate, and reporting witnesses in a stable format.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from agent.events import EventBus

DEFAULT_MAX_CHECKS = 200_000
DEFAULT_TIMEOUT = 20.0


class SandboxTools:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus

    def search_counterexample(
        self,
        predicate: Callable[..., bool],
        ranges: dict[str, Sequence[Any]],
        max_checks: int = DEFAULT_MAX_CHECKS,
        timeout: float = DEFAULT_TIMEOUT,
        max_witnesses: int = 5,
    ) -> str:
        """Evaluate ``predicate`` over the product of ``ranges``; report failures.

        ``predicate`` is called with keyword arguments named by ``ranges``. A
        return of False -- or a raised exception -- counts as a counterexample,
        since a claim that crashes on a legal input is not true of that input.
        """
        if not ranges:
            return "search_counterexample needs at least one variable range."

        names = list(ranges)
        pools = [list(ranges[n]) for n in names]
        space = 1
        for pool in pools:
            space *= max(1, len(pool))

        self.bus.tool(
            "search_counterexample",
            f"sweeping {space:,} assignments over {', '.join(names)}",
        )

        witnesses: list[str] = []
        errors: list[str] = []
        checked = 0
        started = time.time()
        exhausted = True

        for combo in itertools.product(*pools):
            if checked >= max_checks:
                exhausted = False
                break
            if time.time() - started > timeout:
                exhausted = False
                break
            checked += 1
            kwargs = dict(zip(names, combo, strict=True))
            try:
                ok = predicate(**kwargs)
            except Exception as exc:  # noqa: BLE001 - a crash is a failure
                errors.append(f"{kwargs} -> raised {type(exc).__name__}: {exc}")
                if len(errors) >= max_witnesses:
                    break
                continue
            if not ok:
                witnesses.append(str(kwargs))
                if len(witnesses) >= max_witnesses:
                    break

        elapsed = time.time() - started
        header = (
            f"Checked {checked:,} of {space:,} assignments in {elapsed:.2f}s"
            + ("." if exhausted else " (stopped early: hit max_checks or timeout).")
        )

        if witnesses:
            body = "\n".join(f"  COUNTEREXAMPLE: {w}" for w in witnesses)
            return f"{header}\nStatement is FALSE.\n{body}"
        if errors:
            body = "\n".join(f"  ERROR: {e}" for e in errors)
            return (
                f"{header}\nPredicate raised on some inputs -- fix the predicate "
                f"or restrict the domain:\n{body}"
            )
        verdict = (
            "No counterexample in the searched range. This is EVIDENCE, NOT PROOF"
            if exhausted
            else "No counterexample found before the search was cut short. Weak evidence"
        )
        return f"{header}\n{verdict}."

    def check_identity(
        self, lhs: str, rhs: str, symbols: str = "", assumptions: str = "positive"
    ) -> str:
        """Decide a symbolic identity ``lhs == rhs`` with sympy.

        ``symbols`` is a space-separated list, e.g. "n k". ``assumptions`` is
        passed to sympy.symbols (e.g. "positive", "integer", "real").
        """
        self.bus.tool("check_identity", f"{lhs} == {rhs}")
        try:
            import sympy
        except ImportError:  # pragma: no cover
            return "sympy is not installed."

        try:
            kwargs = {assumptions: True} if assumptions else {}
            names = symbols.split()
            local: dict[str, Any] = {}
            if names:
                created = sympy.symbols(symbols, **kwargs)
                # sympy.symbols returns a bare Symbol for a single name and a
                # tuple for several; normalize before zipping.
                if not isinstance(created, (tuple, list)):
                    created = (created,)
                local = dict(zip(names, created, strict=True))

            left = sympy.sympify(lhs, locals=local)
            right = sympy.sympify(rhs, locals=local)
            difference = sympy.simplify(left - right)
        except Exception as exc:  # noqa: BLE001 - sympify raises many types
            return f"Could not evaluate: {type(exc).__name__}: {exc}"

        if difference == 0:
            return f"IDENTITY HOLDS: {lhs} == {rhs} (simplified difference is 0)."
        return (
            f"NOT AN IDENTITY. {lhs} - ({rhs}) simplifies to {difference}, not 0.\n"
            "Note sympy failing to simplify is not a disproof -- substitute concrete "
            "values with search_counterexample to confirm."
        )


def make_sandbox_tools(tools: SandboxTools) -> dict[str, Any]:
    return {
        "search_counterexample": {
            "tool": tools.search_counterexample,
            "description": (
                "search_counterexample(predicate: Callable, ranges: dict[str, Sequence], "
                "max_checks: int = 200000, timeout: float = 20.0, max_witnesses: int = 5) -> str. "
                "Brute-force a conjecture over small cases. Define a predicate taking keyword "
                "args and returning bool, e.g. "
                "search_counterexample(lambda n, k: comb(n, k) >= 1, {'n': range(1, 30), "
                "'k': range(0, 30)}). ALWAYS run this before formalize_claim -- it is "
                "milliseconds against Aristotle's minutes, and finding a counterexample here "
                "saves the whole proof attempt. Absence of a counterexample is evidence, not proof."
            ),
        },
        "check_identity": {
            "tool": tools.check_identity,
            "description": (
                "check_identity(lhs: str, rhs: str, symbols: str = '', "
                "assumptions: str = 'positive') -> str. Decide a closed-form identity with "
                "sympy, e.g. check_identity('n*(n+1)/2', 'Sum(k, (k, 1, n)).doit()', 'n k'). "
                "Use to sanity-check algebra before formalizing."
            ),
        },
    }
