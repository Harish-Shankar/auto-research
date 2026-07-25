"""Regression tests for prompt composition.

`rlms` replaces the built-in system prompt with `custom_system_prompt` and then
runs `.format(custom_tools_section=...)` over the result. Both facts are easy to
miss and fail silently-ish: a prompt without the protocol produces an agent that
writes prose and never executes anything, and an unescaped LaTeX brace raises
KeyError at startup. These tests pin both down.
"""

from __future__ import annotations

import pytest

from agent.config import build_system_prompt, load_prompt
from agent.roles import ROLE_SPECS
from rlm.environments.base_env import format_tools_for_prompt

PROMPT_NAMES = ["root", *(spec.prompt_file for spec in ROLE_SPECS)]


def _render(name: str, tools: dict | None = None) -> str:
    """Reproduce exactly what rlms does to the prompt before use."""
    section = format_tools_for_prompt(tools) if tools else ""
    return build_system_prompt(name).format(
        custom_tools_section=f"\n6. Custom tools:\n{section}" if section else ""
    )


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_prompt_formats_without_raising(name):
    """LaTeX braces in our prompts must not blow up str.format."""
    _render(name)


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_prompt_carries_the_repl_protocol(name):
    """Without this the model never emits executable code and the run is inert."""
    rendered = _render(name)
    assert "```repl" in rendered, "model would never write an executable block"
    assert 'answer["ready"]' in rendered, "model would never be able to finish"
    assert "SHOW_VARS" in rendered


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_domain_text_survives_verbatim(name):
    """Every brace-bearing line must round-trip through the escaping intact."""
    raw = load_prompt(name)
    rendered = _render(name)
    lost = [
        line
        for line in raw.splitlines()
        if ("{" in line or "}" in line) and line not in rendered
    ]
    assert not lost, f"escaping mangled: {lost[:3]}"


def test_tool_descriptions_reach_the_prompt():
    tools = {
        "formalize_claim": {"tool": lambda: None, "description": "send to Aristotle"},
        "research": {"tool": object(), "description": "shared context"},
    }
    rendered = _render("root", tools)
    assert "formalize_claim" in rendered
    assert "send to Aristotle" in rendered
    # Non-callables are injected as data and must still be described.
    assert "shared context" in rendered


def test_root_prompt_states_the_deliverable_and_the_gate():
    rendered = _render("root")
    assert "self-contained" in rendered.lower()
    assert "submit_proof" in rendered
    assert "assumed" in rendered


def test_missing_prompt_file_is_a_clear_error():
    with pytest.raises(FileNotFoundError, match="missing prompt file"):
        load_prompt("no_such_prompt")
