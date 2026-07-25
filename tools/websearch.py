"""General web search for literature lookup.

Backend is chosen from whatever key is present, falling back to DuckDuckGo's
HTML endpoint so the tool works with no configuration at all. Every failure path
returns a readable string rather than raising: a failed search should make the
agent try another angle, not abort the run.
"""

from __future__ import annotations

import html
import os
import re
from typing import Any

import httpx

from agent.events import EventBus

DEFAULT_TIMEOUT = 30.0
DDG_URL = "https://html.duckduckgo.com/html/"
TAVILY_URL = "https://api.tavily.com/search"
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"

_TAG_RX = re.compile(r"<[^>]+>")
_RESULT_RX = re.compile(
    r'<a[^>]+class="result__a"[^>]*href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>'
    r'(?:.*?<a[^>]+class="result__snippet"[^>]*>(?P<snippet>.*?)</a>)?',
    re.DOTALL,
)


def _strip_html(raw: str) -> str:
    return html.unescape(_TAG_RX.sub("", raw or "")).strip()


class WebSearchClient:
    def __init__(self, bus: EventBus, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.bus = bus
        self.timeout = timeout
        self.tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
        self.brave_key = os.environ.get("BRAVE_API_KEY", "").strip()

    @property
    def backend(self) -> str:
        if self.tavily_key:
            return "tavily"
        if self.brave_key:
            return "brave"
        return "duckduckgo"

    def search(self, query: str, max_results: int = 6) -> str:
        """Search the web. Returns titles, URLs and snippets."""
        self.bus.tool("web_search", f"{self.backend}: {query}")
        max_results = max(1, min(max_results, 15))
        try:
            if self.backend == "tavily":
                results = self._tavily(query, max_results)
            elif self.backend == "brave":
                results = self._brave(query, max_results)
            else:
                results = self._duckduckgo(query, max_results)
        except httpx.HTTPError as exc:
            return f"Web search failed ({self.backend}): {exc}"
        except Exception as exc:  # noqa: BLE001 - parsing third-party HTML
            return f"Web search error ({self.backend}): {type(exc).__name__}: {exc}"

        if not results:
            return f"No web results for {query!r}."
        return "\n\n".join(
            f"{t}\n  {u}\n  {s}" if s else f"{t}\n  {u}" for t, u, s in results
        )

    # -- backends ---------------------------------------------------------
    def _tavily(self, query: str, n: int) -> list[tuple[str, str, str]]:
        response = httpx.post(
            TAVILY_URL,
            json={"api_key": self.tavily_key, "query": query, "max_results": n},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return [
            (r.get("title", ""), r.get("url", ""), (r.get("content") or "")[:300])
            for r in response.json().get("results", [])[:n]
        ]

    def _brave(self, query: str, n: int) -> list[tuple[str, str, str]]:
        response = httpx.get(
            BRAVE_URL,
            params={"q": query, "count": n},
            headers={"X-Subscription-Token": self.brave_key, "Accept": "application/json"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        results = response.json().get("web", {}).get("results", [])
        return [
            (r.get("title", ""), r.get("url", ""), _strip_html(r.get("description", ""))[:300])
            for r in results[:n]
        ]

    def _duckduckgo(self, query: str, n: int) -> list[tuple[str, str, str]]:
        response = httpx.post(
            DDG_URL,
            data={"q": query},
            timeout=self.timeout,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
                )
            },
        )
        response.raise_for_status()
        out: list[tuple[str, str, str]] = []
        for match in _RESULT_RX.finditer(response.text):
            url = html.unescape(match.group("url"))
            # DDG wraps results in a redirect; recover the real target.
            if "uddg=" in url:
                from urllib.parse import parse_qs, unquote, urlparse

                qs = parse_qs(urlparse(url).query)
                url = unquote(qs.get("uddg", [url])[0])
            out.append(
                (
                    _strip_html(match.group("title")),
                    url,
                    _strip_html(match.group("snippet") or "")[:300],
                )
            )
            if len(out) >= n:
                break
        return out


def make_websearch_tools(client: WebSearchClient) -> dict[str, Any]:
    return {
        "web_search": {
            "tool": client.search,
            "description": (
                "web_search(query: str, max_results: int = 6) -> str. General web search for "
                "known bounds, open problems, survey articles, and results that are not on "
                "arXiv. Prefer arxiv_search for papers; use this for orientation and for "
                "checking whether a result is already known."
            ),
        }
    }
