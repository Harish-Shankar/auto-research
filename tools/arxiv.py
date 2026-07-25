"""Literature ingest: arXiv search and PDF loading.

Ingested papers land in the ``ResearchContext`` rather than being returned as
text. That is the whole point of the RLM shape: a subagent gets a paper_id and
pages through the document with ``research.grep`` / ``research.read`` instead of
carrying 60k characters in its context window.
"""

from __future__ import annotations

import io
import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from agent.context import ResearchContext
from agent.events import EventBus

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
DEFAULT_TIMEOUT = 60.0
MAX_PDF_BYTES = 40 * 1024 * 1024

# arXiv asks callers to leave ~3s between API hits and returns 429 otherwise.
# The gap is enforced process-wide because several subagents may search at once.
ARXIV_MIN_INTERVAL = 3.0
_rate_lock = threading.Lock()
_last_request = 0.0

_ARXIV_ID_RX = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def _throttle() -> None:
    global _last_request
    with _rate_lock:
        wait = ARXIV_MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def _text(node: ET.Element | None, default: str = "") -> str:
    if node is None or node.text is None:
        return default
    return re.sub(r"\s+", " ", node.text).strip()


def normalize_arxiv_id(value: str) -> str | None:
    """Accept a bare id, an abs/pdf URL, or 'arXiv:xxxx.yyyyy'."""
    match = _ARXIV_ID_RX.search(value)
    return match.group(1) if match else None


class LiteratureClient:
    """arXiv search plus PDF ingest into the shared research context."""

    def __init__(
        self,
        bus: EventBus,
        research: ResearchContext,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.bus = bus
        self.research = research
        self.timeout = timeout

    def _get_with_retry(
        self, url: str, params: dict[str, Any] | None = None, retries: int = 3
    ) -> httpx.Response:
        """GET with arXiv's rate limit respected and 429 backoff."""
        delay = ARXIV_MIN_INTERVAL
        last: httpx.HTTPError | None = None
        for attempt in range(retries):
            _throttle()
            try:
                response = httpx.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                    follow_redirects=True,
                    headers={"User-Agent": "auto-research/0.1"},
                )
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                last = exc
                # 429 = rate limited, 503 = arXiv shedding load. Both are worth
                # retrying; anything else is a real error.
                if exc.response.status_code not in (429, 503) or attempt == retries - 1:
                    raise
                self.bus.tool(
                    "arxiv",
                    f"HTTP {exc.response.status_code}, retrying in {delay:.0f}s",
                )
                time.sleep(delay)
                delay *= 2
        assert last is not None
        raise last

    # -- search -----------------------------------------------------------
    def search(self, query: str, max_results: int = 8) -> str:
        """Search arXiv. Quote multi-word phrases to avoid an implicit OR."""
        self.bus.tool("arxiv_search", f"arxiv: {query}")
        max_results = max(1, min(max_results, 30))
        try:
            response = self._get_with_retry(
                ARXIV_API,
                params={
                    "search_query": query,
                    "max_results": max_results,
                    "sortBy": "relevance",
                },
            )
            root = ET.fromstring(response.text)
        except httpx.HTTPError as exc:
            return f"arXiv request failed: {exc}"
        except ET.ParseError as exc:
            return f"arXiv returned unparseable XML: {exc}"

        entries = root.findall(f"{ATOM}entry")
        if not entries:
            return f"No arXiv results for {query!r}."

        blocks: list[str] = []
        for entry in entries:
            raw_id = _text(entry.find(f"{ATOM}id"))
            arxiv_id = normalize_arxiv_id(raw_id) or raw_id
            title = _text(entry.find(f"{ATOM}title"))
            authors = [
                _text(a.find(f"{ATOM}name"))
                for a in entry.findall(f"{ATOM}author")
            ]
            published = _text(entry.find(f"{ATOM}published"))[:10]
            summary = _text(entry.find(f"{ATOM}summary"))
            if len(summary) > 500:
                summary = summary[:500] + "…"
            who = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
            blocks.append(
                f"arXiv:{arxiv_id} ({published})\n  {title}\n  {who}\n  {summary}"
            )
        blocks.append(
            "\nTo read one in full: load_arxiv('<id>') then research.grep(...) / research.read(...)."
        )
        return "\n\n".join(blocks)

    # -- ingest -----------------------------------------------------------
    def load_arxiv(self, arxiv_id: str) -> str:
        """Download an arXiv PDF and register it in the research context."""
        normalized = normalize_arxiv_id(arxiv_id)
        if normalized is None:
            return f"{arxiv_id!r} does not look like an arXiv id."
        return self.load_pdf(
            f"https://arxiv.org/pdf/{normalized}", title=f"arXiv:{normalized}"
        )

    def load_pdf(self, url: str, title: str = "") -> str:
        """Download a PDF, extract its text, and register it as a paper."""
        self.bus.tool("load_pdf", f"loading {url}")
        try:
            content = self._get_with_retry(url).content
        except httpx.HTTPError as exc:
            return f"Could not download {url}: {exc}"

        if len(content) > MAX_PDF_BYTES:
            return f"{url} is {len(content) / 1e6:.0f} MB, too large to ingest."

        text = extract_pdf_text(content)
        if not text.strip():
            return f"No extractable text in {url} (scanned or image-only PDF?)."

        paper_id = self.research.add_paper(
            title=title or url.rsplit("/", 1)[-1], text=text, source=url
        )
        paper = self.research.get_paper(paper_id)
        n_sections = len(paper.sections())
        return (
            f"Loaded {url} as paper_id={paper_id!r} "
            f"({len(text):,} chars, {len(paper.lines):,} lines, {n_sections} headings).\n"
            f"Use research.sections({paper_id!r}) to see its structure, then "
            f"research.read({paper_id!r}, start, end) or research.grep(pattern)."
        )


def extract_pdf_text(data: bytes) -> str:
    """Extract text from PDF bytes, tolerating per-page failures."""
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover
        return ""

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception:  # noqa: BLE001 - malformed PDFs are common
        return ""

    pages: list[str] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            pages.append(f"[page {i}]\n{page.extract_text() or ''}")
        except Exception:  # noqa: BLE001 - skip the bad page, keep the rest
            pages.append(f"[page {i}] (extraction failed)")
    return "\n\n".join(pages)


def make_literature_tools(client: LiteratureClient) -> dict[str, Any]:
    return {
        "arxiv_search": {
            "tool": client.search,
            "description": (
                "arxiv_search(query: str, max_results: int = 8) -> str. Search arXiv. "
                'Quote phrases: all:"prophet inequality". Field prefixes: ti:, au:, abs:, cat:. '
                "Returns ids and abstracts only -- call load_arxiv(id) to read a paper in full."
            ),
        },
        "load_arxiv": {
            "tool": client.load_arxiv,
            "description": (
                "load_arxiv(arxiv_id: str) -> str. Download an arXiv paper and register it "
                "in the shared research context. Returns its paper_id; read it with "
                "research.sections/read/grep rather than pasting it into your context."
            ),
        },
        "load_pdf": {
            "tool": client.load_pdf,
            "description": (
                "load_pdf(url: str, title: str = '') -> str. Same as load_arxiv but for any "
                "PDF URL. Returns the paper_id it was registered under."
            ),
        },
    }
