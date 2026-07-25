"""Assembling and running the root agent."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rlm import RLM
from rlm.logger import RLMLogger

from agent.budget import RunBudget
from agent.config import Config, build_system_prompt
from agent.context import ResearchContext
from agent.events import EventBus, RunEvent
from agent.roles import build_roles
from tools.aristotle import AristotleClient, make_aristotle_tools
from tools.arxiv import LiteratureClient, make_literature_tools
from tools.latex import ProofWriter, make_latex_tools
from tools.loogle import LoogleClient, make_loogle_tools
from tools.sandbox import SandboxTools, make_sandbox_tools
from tools.websearch import WebSearchClient, make_websearch_tools

RESEARCH_TOOL_DESCRIPTION = (
    "Shared ResearchContext -- the memory of this run. "
    ".question, .summary(), .list_papers(), .sections(paper_id), "
    ".read(paper_id, start, end), .grep(pattern, paper_id=None, context=0), "
    ".add_claim(kind, statement_latex) -> claim_id, .claims_table(), "
    ".get_claim(cid), .set_status(cid, status), .open_claims(), "
    ".verified_claims(), .add_note(text). Subagents share this object, so "
    "anything recorded here is visible to all of them."
)


@dataclass
class ResearchRun:
    """Everything a run needs, wired together."""

    config: Config
    research: ResearchContext
    budget: RunBudget
    bus: EventBus
    root: RLM
    writer: ProofWriter
    aristotle: AristotleClient
    literature: LiteratureClient
    logger: RLMLogger | None
    run_dir: Path

    def completion(self, prompt: str | None = None) -> Any:
        """Run the root agent to completion. Blocks."""
        started = time.time()
        self.bus.emit(
            RunEvent(
                "run_start",
                self.research.question,
                detail={"run_dir": str(self.run_dir), "model": self.config.root_model},
            )
        )
        try:
            result = self.root.completion(prompt or self.research.question)
        finally:
            elapsed = time.time() - started
            self.bus.emit(
                RunEvent(
                    "run_end",
                    f"finished in {elapsed:.0f}s",
                    detail={
                        "elapsed": elapsed,
                        "totals": str(self.budget.totals()),
                        "proof": str(self.writer.accepted_path)
                        if self.writer.accepted_path
                        else None,
                    },
                )
            )
        self.budget.record(result.usage_summary)
        return result


def build_tool_registry(
    *,
    bus: EventBus,
    research: ResearchContext,
    config: Config,
    run_dir: Path,
) -> tuple[dict[str, Any], AristotleClient, LiteratureClient, ProofWriter]:
    """Construct every tool client and return them as a name -> entry registry."""
    aristotle = AristotleClient(
        bus,
        research,
        workdir=run_dir / "aristotle",
        mock=config.aristotle_mock,
        poll_interval=config.aristotle_poll_interval,
        refresh_interval=config.aristotle_refresh_interval,
    )
    literature = LiteratureClient(bus, research)
    loogle = LoogleClient(bus)
    sandbox = SandboxTools(bus)
    websearch = WebSearchClient(bus)
    writer = ProofWriter(bus, research, run_dir)

    registry: dict[str, Any] = {}
    registry.update(make_aristotle_tools(aristotle))
    registry.update(make_literature_tools(literature))
    registry.update(make_loogle_tools(loogle))
    registry.update(make_sandbox_tools(sandbox))
    registry.update(make_websearch_tools(websearch))
    registry.update(make_latex_tools(writer))
    return registry, aristotle, literature, writer


def build_run(
    question: str,
    config: Config | None = None,
    bus: EventBus | None = None,
    *,
    enable_logger: bool = True,
) -> ResearchRun:
    """Wire a complete run: context, tools, roles, and the root RLM."""
    config = config or Config.from_env()
    bus = bus or EventBus()
    research = ResearchContext(question)
    budget = RunBudget(max_budget=config.max_budget)

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    registry, aristotle, literature, writer = build_tool_registry(
        bus=bus, research=research, config=config, run_dir=run_dir
    )

    # Roles are built from the registry, then added to it, so the root sees
    # both the leaf tools and the subagents.
    roles = build_roles(
        registry=registry,
        research=research,
        budget=budget,
        bus=bus,
        config=config,
    )

    root_tools: dict[str, Any] = {**registry, **roles}
    root_tools["research"] = {"tool": research, "description": RESEARCH_TOOL_DESCRIPTION}

    logger = RLMLogger(log_dir=str(run_dir / "trajectory")) if enable_logger else None

    root = RLM(
        backend=config.backend,
        backend_kwargs=config.backend_kwargs(config.root_model),
        environment="local",
        depth=0,
        max_depth=config.max_depth,
        max_iterations=config.root_max_iterations,
        max_budget=config.max_budget,
        max_timeout=config.max_timeout,
        custom_system_prompt=build_system_prompt("root"),
        custom_tools=root_tools,
        # Roles are not re-exposed to rlms' own rlm_query children: a nested
        # generic subcall spawning typed subagents makes the tree hard to
        # reason about, and the root is the only place delegation belongs.
        custom_sub_tools=registry,
        logger=logger,
        verbose=config.verbose,
        on_iteration_start=lambda i, total: bus.emit(
            RunEvent(
                "iteration",
                f"iteration {i}/{total}",
                detail={"iteration": i, "total": total},
            )
        ),
        on_subcall_start=lambda depth, model, prompt: bus.emit(
            RunEvent("role_start", prompt[:200], role="rlm_query", depth=depth)
        ),
        on_subcall_complete=lambda depth, model, elapsed, err: bus.emit(
            RunEvent(
                "role_end",
                err or f"done in {elapsed:.1f}s",
                role="rlm_query",
                depth=depth,
            )
        ),
    )

    return ResearchRun(
        config=config,
        research=research,
        budget=budget,
        bus=bus,
        root=root,
        writer=writer,
        aristotle=aristotle,
        literature=literature,
        logger=logger,
        run_dir=run_dir,
    )
