"""Mathlib declaration search via Loogle.

Aristotle writes better Lean when it is pointed at declarations that actually
exist. Loogle's JSON endpoint is public and unauthenticated; its response shape
carries no stability guarantee, so everything here is parsed defensively.
"""

from __future__ import annotations

from typing import Any

import httpx

from agent.events import EventBus

LOOGLE_URL = "https://loogle.lean-lang.org/json"
DEFAULT_TIMEOUT = 30.0


def _format_hits(data: dict[str, Any], limit: int) -> str:
    hits = data.get("hits") or []
    if not isinstance(hits, list) or not hits:
        return data.get("header") or "No matching Mathlib declarations."

    lines: list[str] = []
    header = (data.get("header") or "").strip()
    if header:
        lines.append(header)

    for hit in hits[:limit]:
        if not isinstance(hit, dict):
            continue
        name = hit.get("name", "?")
        type_sig = (hit.get("type") or "").strip()
        module = hit.get("module", "")
        lines.append(f"- {name}{(' ' + type_sig) if type_sig else ''}")
        if module:
            lines.append(f"    (in {module})")
        doc = (hit.get("doc") or "").strip()
        if doc:
            first = doc.split("\n\n")[0].replace("\n", " ")
            lines.append(f"    {first[:200]}")

    total = data.get("count")
    if isinstance(total, int) and total > limit:
        lines.append(f"... {total - limit} more results not shown")
    return "\n".join(lines)


class LoogleClient:
    """Blocking Loogle search."""

    def __init__(self, bus: EventBus, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.bus = bus
        self.timeout = timeout

    def search(self, query: str, limit: int = 12) -> str:
        """Search Mathlib for declarations matching a Loogle query."""
        self.bus.tool("loogle", f"loogle: {query}")
        try:
            response = httpx.get(
                LOOGLE_URL,
                params={"q": query},
                timeout=self.timeout,
                headers={"User-Agent": "auto-research/0.1 (Lean/Mathlib lookup)"},
                follow_redirects=True,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            return f"Loogle request failed: {exc}"
        except ValueError as exc:
            return f"Loogle returned unparseable JSON: {exc}"

        if not isinstance(data, dict):
            return f"Loogle returned unexpected payload of type {type(data).__name__}"
        if data.get("error"):
            return f"Loogle error: {data['error']}"
        return _format_hits(data, limit)


def make_loogle_tools(client: LoogleClient) -> dict[str, Any]:
    return {
        "loogle_search": {
            "tool": client.search,
            "description": (
                "loogle_search(query: str, limit: int = 12) -> str. Search Mathlib for "
                "existing Lean declarations. Query by name ('Nat.add_comm'), by constants "
                "('Real.sqrt, Nat'), by subterm ('_ * (_ ^ _)'), or by conclusion shape "
                "('|- tsum _ = _ * tsum _'). Use this BEFORE asking Aristotle to prove "
                "something, so the statement can cite real Mathlib lemmas instead of "
                "invented names."
            ),
        }
    }
