"""Run configuration, from environment with sane defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from rlm.utils.prompts import RLM_SYSTEM_PROMPT

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _env_float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def load_prompt(name: str) -> str:
    """Raw domain prompt text, exactly as written in prompts/."""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"missing prompt file: {path}")
    return path.read_text(encoding="utf-8")


def build_system_prompt(name: str) -> str:
    """Compose a domain prompt on top of the RLM protocol prompt.

    Two things about ``rlms`` make this necessary rather than optional:

    1. ``custom_system_prompt`` *replaces* the built-in prompt outright
       (``rlm/core/rlm.py``), so a bare domain prompt would leave the model
       never having been told about ```repl``` blocks or the ``answer`` dict --
       it would emit prose forever and the run would produce nothing.

    2. The result is passed through ``str.format(custom_tools_section=...)``.
       So the prompt must contain that placeholder for the tool list to appear,
       and every other brace must be escaped -- our prompts are full of LaTeX
       (``\\begin{proof}``, ``\\sum_{k=1}^n``) and dict literals that would
       otherwise raise KeyError at startup.

    Upstream's ``RLM_SYSTEM_PROMPT`` is already written for ``.format`` and
    carries the placeholder, so it is used verbatim; only our own text is
    escaped.
    """
    domain = load_prompt(name)
    escaped = domain.replace("{", "{{").replace("}", "}}")
    return f"{RLM_SYSTEM_PROMPT}\n\n---\n\n{escaped}"


@dataclass
class Config:
    """Everything tunable about a run."""

    # Models. Defaults are overridable because provider model ids move fast --
    # set ROOT_MODEL / SUB_MODEL in .env rather than editing this.
    backend: str = "gemini"
    root_model: str = "gemini-2.5-pro"
    sub_model: str = "gemini-2.5-flash"

    # Recursion and effort
    max_depth: int = 1  # depth of rlms' own rlm_query below a role
    root_max_iterations: int = 40
    role_max_iterations: int = 20

    # Caps
    max_budget: float | None = None
    max_timeout: float | None = None

    # Aristotle. No call timeout by design: a proof runs to completion.
    aristotle_mock: bool = False
    aristotle_poll_interval: float = 10.0
    aristotle_refresh_interval: float = 20.0

    # Artifacts
    runs_dir: Path = field(default_factory=lambda: Path("runs"))
    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d-%H%M%S"))

    verbose: bool = False

    @classmethod
    def from_env(cls, **overrides: object) -> Config:
        load_dotenv()
        cfg = cls(
            backend=os.environ.get("RLM_BACKEND", "gemini").strip() or "gemini",
            root_model=os.environ.get("ROOT_MODEL", "gemini-2.5-pro").strip(),
            sub_model=os.environ.get("SUB_MODEL", "gemini-2.5-flash").strip(),
            max_depth=_env_int("MAX_DEPTH", 1),
            root_max_iterations=_env_int("ROOT_MAX_ITERATIONS", 40),
            role_max_iterations=_env_int("ROLE_MAX_ITERATIONS", 20),
            max_budget=_env_float("MAX_BUDGET", None),
            max_timeout=_env_float("MAX_TIMEOUT", None),
            aristotle_mock=os.environ.get("ARISTOTLE_MOCK", "").lower()
            in {"1", "true", "yes"},
            aristotle_poll_interval=_env_float("ARISTOTLE_POLL_INTERVAL", 10.0) or 10.0,
            aristotle_refresh_interval=_env_float("ARISTOTLE_REFRESH_INTERVAL", 20.0)
            or 20.0,
            runs_dir=Path(os.environ.get("RUNS_DIR", "runs")),
            verbose=os.environ.get("RLM_VERBOSE", "").lower() in {"1", "true", "yes"},
        )
        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.run_id

    def backend_kwargs(self, model: str) -> dict[str, object]:
        return {"model_name": model}

    def missing_keys(self) -> list[str]:
        """Credentials required for this configuration but absent."""
        missing: list[str] = []
        key_for_backend = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }.get(self.backend)
        if key_for_backend and not os.environ.get(key_for_backend):
            missing.append(key_for_backend)
        if not self.aristotle_mock and not os.environ.get("ARISTOTLE_API_KEY"):
            missing.append("ARISTOTLE_API_KEY")
        return missing
