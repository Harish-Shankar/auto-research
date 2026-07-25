"""Typed subagents.

A role is a child ``RLM`` constructed inside a plain Python function, which is
then injected into the parent's REPL as a custom tool. We do not use ``rlms``'
built-in ``rlm_query`` for these, because that path clones the parent's
configuration wholesale -- same system prompt, same tools, same model. Roles
need to differ in exactly those three things.

Every role shares the one ``ResearchContext``, so a lemma verified inside
``prove_lemma`` is immediately visible to the root and to sibling roles. What a
role receives at call time is `research.summary()` -- a handle plus an index,
not the corpus. It pages in what it needs itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from rlm import RLM

from agent.budget import BudgetExceeded, RunBudget
from agent.config import Config, build_system_prompt
from agent.context import ResearchContext
from agent.events import EventBus, RunEvent


@dataclass
class RoleSpec:
    """A typed subagent: which prompt, which tools, which model."""

    name: str
    prompt_file: str
    tool_names: list[str]
    description: str
    max_iterations: int | None = None
    model: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


ROLE_SPECS: list[RoleSpec] = [
    RoleSpec(
        name="survey_literature",
        prompt_file="literature",
        tool_names=[
            "arxiv_search",
            "load_arxiv",
            "load_pdf",
            "web_search",
            "loogle_search",
        ],
        description=(
            "survey_literature(task: str, focus: str = '') -> str. Spawn a literature "
            "subagent to find what is already known: exact statements of prior results, "
            "best-known upper and lower bounds, and stated open problems. It ingests "
            "papers into the shared research context and returns a structured report. "
            "Give it a precise topic -- it cannot see your reasoning. BLOCKS."
        ),
    ),
    RoleSpec(
        name="prove_lemma",
        prompt_file="prove_lemma",
        tool_names=[
            "formalize_claim",
            "repair_claim",
            "loogle_search",
            "search_counterexample",
            "check_identity",
        ],
        description=(
            "prove_lemma(task: str, focus: str = '') -> str. Spawn a proof subagent to "
            "settle ONE lemma. It sanity-checks small cases, looks up real Mathlib "
            "declarations, sends the statement to Aristotle, and repairs failures. State "
            "the lemma precisely in `task`, including every hypothesis -- it cannot see "
            "your reasoning. Returns the exact statement settled, the verdict, and a "
            "claim_id. BLOCKS, possibly for several minutes."
        ),
    ),
    RoleSpec(
        name="hunt_counterexample",
        prompt_file="counterexample",
        tool_names=[
            "search_counterexample",
            "check_identity",
            "formalize_claim",
            "loogle_search",
        ],
        description=(
            "hunt_counterexample(task: str, focus: str = '') -> str. Spawn an adversarial "
            "subagent that tries to BREAK a statement: boundary cases, degenerate inputs, "
            "brute-force sweeps, and if needed asking Aristotle to prove the negation. Run "
            "this on any conjecture before investing in a proof. Returns either an explicit "
            "verified witness, or exactly what was searched and what was not. BLOCKS."
        ),
    ),
]


def _select(registry: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Pick a subset of the tool registry, ignoring tools that are unavailable."""
    return {name: registry[name] for name in names if name in registry}


def make_role(
    spec: RoleSpec,
    *,
    registry: dict[str, Any],
    research: ResearchContext,
    budget: RunBudget,
    bus: EventBus,
    config: Config,
    depth: int = 1,
) -> Callable[..., str]:
    """Build one role callable, ready for injection as a custom tool."""
    tools = _select(registry, spec.tool_names)
    # The context handle goes to every role. Named `research` because `context`
    # is reserved by rlms.
    tools["research"] = {
        "tool": research,
        "description": (
            "Shared ResearchContext: .summary(), .grep(pattern), .sections(paper_id), "
            ".read(paper_id, a, b), .claims_table(), .add_claim(kind, latex), "
            ".get_claim(cid), .set_status(cid, status), .add_note(text). Read from it "
            "instead of asking for text to be pasted into your prompt."
        ),
    }
    system_prompt = build_system_prompt(spec.prompt_file)
    model = spec.model or config.sub_model
    max_iterations = spec.max_iterations or config.role_max_iterations

    def role(task: str, focus: str = "") -> str:
        try:
            budget.check()
        except BudgetExceeded as exc:
            return f"Cannot start {spec.name}: {exc}"

        bus.emit(
            RunEvent("role_start", task[:200], role=spec.name, depth=depth)
        )
        child = RLM(
            backend=config.backend,
            backend_kwargs=config.backend_kwargs(model),
            environment="local",
            depth=depth,
            max_depth=config.max_depth,
            max_iterations=max_iterations,
            max_budget=budget.remaining(),
            max_timeout=config.max_timeout,
            custom_system_prompt=system_prompt,
            custom_tools=tools,
            # Deeper rlm_query calls inherit the same toolset.
            custom_sub_tools=tools,
            # Roles are solvers, not orchestrators: the upstream orchestrator
            # addendum tells a model to delegate rather than do the work, which
            # is right for the root and wrong here.
            orchestrator=False,
            verbose=config.verbose,
            on_iteration_start=lambda i, total: bus.emit(
                RunEvent(
                    "role_iter",
                    f"iteration {i}/{total}",
                    role=spec.name,
                    depth=depth,
                    detail={"iteration": i, "total": total},
                )
            ),
        )

        prompt = _build_task_prompt(spec, research, task, focus)
        try:
            result = child.completion(prompt)
        except Exception as exc:  # noqa: BLE001 - a failed role must not kill the run
            bus.emit(
                RunEvent("error", f"{spec.name} failed: {exc!r}", role=spec.name, depth=depth)
            )
            return f"{spec.name} failed with {type(exc).__name__}: {exc}"

        budget.record(result.usage_summary)
        response = result.response or "(no response)"
        if result.error:
            response = f"{response}\n\n[subagent ended with error: {result.error}]"

        bus.emit(
            RunEvent(
                "role_end",
                response[:300],
                role=spec.name,
                depth=depth,
                detail={
                    "elapsed": result.execution_time,
                    "cost": (result.usage_summary.total_cost or 0.0)
                    if result.usage_summary
                    else 0.0,
                },
            )
        )
        return response

    role.__name__ = spec.name
    role.__doc__ = spec.description
    return role


def _build_task_prompt(
    spec: RoleSpec, research: ResearchContext, task: str, focus: str
) -> str:
    parts = [
        research.summary(),
        "",
        "---",
        "",
        "# Your task",
        task.strip(),
    ]
    if focus.strip():
        parts += ["", "# Additional focus", focus.strip()]
    parts += [
        "",
        "Use `research` to page through sources rather than working from memory. "
        "Record anything the rest of the team needs with research.add_note or "
        "research.add_claim.",
    ]
    return "\n".join(parts)


def build_roles(
    *,
    registry: dict[str, Any],
    research: ResearchContext,
    budget: RunBudget,
    bus: EventBus,
    config: Config,
    specs: list[RoleSpec] | None = None,
) -> dict[str, Any]:
    """All role tools, as custom_tools entries keyed by role name."""
    out: dict[str, Any] = {}
    for spec in specs or ROLE_SPECS:
        out[spec.name] = {
            "tool": make_role(
                spec,
                registry=registry,
                research=research,
                budget=budget,
                bus=bus,
                config=config,
            ),
            "description": spec.description,
        }
    return out
