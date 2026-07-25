"""The external environment: research state the model pages through.

The RLM paper puts the *prompt* in the REPL so the model can slice it instead of
swallowing it whole. This applies the same idea one level up: the REPL holds a
``ResearchContext`` carrying ingested papers, a claim graph with verification
status, and Aristotle-verified Lean. Root and subagents share one instance, so a
lemma verified inside a subagent is immediately visible to everyone else.

Injected into the REPL as ``research`` (``context`` is a reserved name in rlms).
Methods return display-ready strings rather than nested objects, because their
output goes straight into a model's context window.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Literal

ClaimKind = Literal[
    "theorem", "lemma", "corollary", "proposition", "definition", "counterexample"
]
ClaimStatus = Literal[
    "conjectured",  # stated, no evidence either way
    "verifying",  # an Aristotle project is in flight
    "verified",  # Aristotle produced a complete Lean proof
    "refuted",  # shown false (counterexample, or Aristotle proved the negation)
    "failed",  # Aristotle tried and could not settle it
    "assumed",  # deliberately taken as a hypothesis; must be stated as such
]

TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"verified", "refuted", "failed", "assumed"}
)

_STATUS_GLYPH = {
    "conjectured": "○",
    "verifying": "⟳",
    "verified": "✓",
    "refuted": "✗",
    "failed": "!",
    "assumed": "~",
}


# Heading detection. Markup forms are unambiguous; the PDF-text forms are
# deliberately strict (bounded length, must start with a capital, must not end
# in sentence punctuation) so that ordinary prose lines are not mistaken for
# headings in an 80k-character extraction.
_MARKUP_HEADING_RX = re.compile(
    r"^\s*(?:\\(?:sub)*section\*?\{(?P<tex>[^}]*)\}|#{1,4}\s+(?P<md>.+))"
)
_NUMBERED_HEADING_RX = re.compile(
    r"^\d+(?:\.\d+){0,2}\.?\s+[A-Z][A-Za-z][A-Za-z0-9 ,'\-:()]{2,70}[^.,;:]$"
)
_NAMED_HEADING_RX = re.compile(
    r"^(?:Abstract|Introduction|Preliminaries|Related Work|Background|Notation|"
    r"Conclusion|Conclusions|Discussion|References|Bibliography|Acknowledg(?:e)?ments|"
    r"Appendix(?:\s+[A-Z])?|Open Problems?|Future Work)\s*$",
    re.IGNORECASE,
)


def _slug(text: str, max_words: int = 5) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    skip = {"the", "a", "an", "of", "for", "and", "is", "to", "in", "that", "any"}
    keep = [w for w in words if w not in skip][:max_words]
    return "-".join(keep) or "claim"


def normalize_statement(statement: str) -> str:
    """Canonical form used to detect that two claims are the same statement."""
    return re.sub(r"\s+", " ", statement).strip().rstrip(".")


@dataclass
class Paper:
    """An ingested source document."""

    paper_id: str
    title: str
    source: str = ""
    text: str = ""

    @property
    def lines(self) -> list[str]:
        return self.text.splitlines()

    def sections(self) -> list[tuple[int, str]]:
        """(line_number, heading) pairs.

        Handles three shapes, because papers arrive by different routes:
        LaTeX source (``\\section{...}``), markdown (``## ...``), and text
        extracted from a PDF, where a heading is just a line like
        ``3.1 Preliminaries`` with no markup at all.
        """
        out: list[tuple[int, str]] = []
        for i, line in enumerate(self.lines, start=1):
            m = _MARKUP_HEADING_RX.match(line)
            if m:
                out.append((i, (m.group("tex") or m.group("md") or "").strip()))
                continue
            stripped = line.strip()
            if _NUMBERED_HEADING_RX.match(stripped) or _NAMED_HEADING_RX.match(stripped):
                out.append((i, stripped))
        return out


@dataclass
class Claim:
    """A mathematical statement plus everything we learned about it."""

    claim_id: str
    kind: ClaimKind
    statement_latex: str
    status: ClaimStatus = "conjectured"
    lean_code: str | None = None
    project_id: str | None = None  # Aristotle project, for follow-up repair
    task_id: str | None = None
    depends_on: list[str] = field(default_factory=list)
    provenance: str = ""  # which role produced it
    note: str = ""  # verdict summary from Aristotle, or why it was assumed

    @property
    def glyph(self) -> str:
        return _STATUS_GLYPH.get(self.status, "?")

    def one_line(self, width: int = 90) -> str:
        stmt = normalize_statement(self.statement_latex)
        if len(stmt) > width:
            stmt = stmt[: width - 1] + "…"
        return f"{self.glyph} [{self.claim_id}] ({self.kind}/{self.status}) {stmt}"


class ResearchContext:
    """Shared, thread-safe research state. Injected into every REPL as ``research``."""

    def __init__(self, question: str) -> None:
        self.question = question
        self._papers: dict[str, Paper] = {}
        self._claims: dict[str, Claim] = {}
        self._notes: list[str] = []
        self._lock = threading.RLock()

    # -- papers -----------------------------------------------------------
    def add_paper(
        self, title: str, text: str, source: str = "", paper_id: str | None = None
    ) -> str:
        """Register a source document. Returns its paper_id."""
        with self._lock:
            pid = paper_id or self._unique(_slug(title), self._papers)
            self._papers[pid] = Paper(
                paper_id=pid, title=title, source=source, text=text
            )
            return pid

    def get_paper(self, paper_id: str) -> Paper:
        """The Paper object itself. Raises KeyError if unknown."""
        return self._paper(paper_id)

    def list_papers(self) -> str:
        """Table of ingested sources: id, size, title."""
        with self._lock:
            if not self._papers:
                return "No papers ingested."
            rows = [
                f"  {p.paper_id:<24} {len(p.text):>8,} chars  {p.title}"
                for p in self._papers.values()
            ]
        return "Papers:\n" + "\n".join(rows)

    def sections(self, paper_id: str) -> str:
        """Section headings of a paper, with line numbers to read() from."""
        paper = self._paper(paper_id)
        secs = paper.sections()
        if not secs:
            return f"{paper_id}: no headings detected ({len(paper.lines)} lines)."
        return f"{paper_id} sections:\n" + "\n".join(
            f"  line {n:>6}: {h}" for n, h in secs
        )

    def read(self, paper_id: str, start: int = 1, end: int | None = None) -> str:
        """Read lines [start, end] of a paper (1-indexed, end inclusive)."""
        paper = self._paper(paper_id)
        lines = paper.lines
        start = max(1, start)
        end = len(lines) if end is None else min(end, len(lines))
        if start > len(lines):
            return f"(start line {start} is past end of {paper_id}: {len(lines)} lines)"
        body = "\n".join(
            f"{i:>6}| {lines[i - 1]}" for i in range(start, end + 1)
        )
        return f"--- {paper_id} lines {start}-{end} of {len(lines)} ---\n{body}"

    def grep(
        self,
        pattern: str,
        paper_id: str | None = None,
        context: int = 0,
        max_hits: int = 40,
    ) -> str:
        """Regex search across papers. ``context`` adds surrounding lines."""
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            return f"bad regex {pattern!r}: {exc}"

        with self._lock:
            targets = (
                [self._papers[paper_id]] if paper_id else list(self._papers.values())
            )
        if paper_id and not targets:
            return f"unknown paper_id {paper_id!r}"

        chunks: list[str] = []
        hits = 0
        for paper in targets:
            lines = paper.lines
            for i, line in enumerate(lines, start=1):
                if not rx.search(line):
                    continue
                hits += 1
                if hits > max_hits:
                    chunks.append(f"... truncated at {max_hits} hits")
                    return "\n".join(chunks)
                if context <= 0:
                    chunks.append(f"{paper.paper_id}:{i}: {line.strip()}")
                else:
                    lo, hi = max(1, i - context), min(len(lines), i + context)
                    block = "\n".join(
                        f"  {j:>6}| {lines[j - 1]}" for j in range(lo, hi + 1)
                    )
                    chunks.append(f"{paper.paper_id}:{i}:\n{block}")
        return "\n".join(chunks) if chunks else f"no matches for {pattern!r}"

    # -- claims -----------------------------------------------------------
    def add_claim(
        self,
        kind: ClaimKind,
        statement_latex: str,
        claim_id: str | None = None,
        depends_on: list[str] | None = None,
        provenance: str = "",
    ) -> str:
        """Register a claim. Returns its claim_id.

        If an identical statement is already registered its existing id is
        returned instead, so the same lemma discovered by two subagents does not
        become two nodes (and does not get verified twice).
        """
        norm = normalize_statement(statement_latex)
        with self._lock:
            for existing in self._claims.values():
                if normalize_statement(existing.statement_latex) == norm:
                    return existing.claim_id
            cid = claim_id or self._unique(
                f"{kind[:3]}:{_slug(statement_latex)}", self._claims
            )
            self._claims[cid] = Claim(
                claim_id=cid,
                kind=kind,
                statement_latex=statement_latex,
                depends_on=list(depends_on or []),
                provenance=provenance,
            )
            return cid

    def get_claim(self, claim_id: str) -> Claim | None:
        with self._lock:
            return self._claims.get(claim_id)

    def find_claim(self, statement_latex: str) -> Claim | None:
        norm = normalize_statement(statement_latex)
        with self._lock:
            for claim in self._claims.values():
                if normalize_statement(claim.statement_latex) == norm:
                    return claim
        return None

    def set_status(
        self,
        claim_id: str,
        status: ClaimStatus,
        note: str = "",
        lean_code: str | None = None,
        project_id: str | None = None,
        task_id: str | None = None,
    ) -> str:
        with self._lock:
            claim = self._claims.get(claim_id)
            if claim is None:
                return f"unknown claim_id {claim_id!r}"
            claim.status = status
            if note:
                claim.note = note
            if lean_code is not None:
                claim.lean_code = lean_code
            if project_id is not None:
                claim.project_id = project_id
            if task_id is not None:
                claim.task_id = task_id
            return claim.one_line()

    def claims(self) -> list[Claim]:
        with self._lock:
            return list(self._claims.values())

    def claims_table(self) -> str:
        """All claims, one per line, with status glyphs."""
        with self._lock:
            claims = list(self._claims.values())
        if not claims:
            return "No claims registered yet."
        lines = [c.one_line() for c in claims]
        counts: dict[str, int] = {}
        for c in claims:
            counts[c.status] = counts.get(c.status, 0) + 1
        tally = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
        return "Claims:\n" + "\n".join(f"  {ln}" for ln in lines) + f"\n({tally})"

    def open_claims(self) -> list[Claim]:
        """Claims that still need work before a proof can be finalized."""
        with self._lock:
            return [
                c for c in self._claims.values() if c.status not in TERMINAL_STATUSES
            ]

    def verified_claims(self) -> list[Claim]:
        with self._lock:
            return [c for c in self._claims.values() if c.status == "verified"]

    # -- notes / summary --------------------------------------------------
    def add_note(self, text: str) -> str:
        with self._lock:
            self._notes.append(text)
            return f"noted ({len(self._notes)} total)"

    def notes(self) -> list[str]:
        with self._lock:
            return list(self._notes)

    def summary(self) -> str:
        """Compact overview, cheap enough to prepend to every subagent prompt."""
        parts = [f"# Research question\n{self.question}", "", self.list_papers(), ""]
        parts.append(self.claims_table())
        with self._lock:
            notes = list(self._notes)
        if notes:
            recent = notes[-8:]
            parts += ["", "Notes:"] + [f"  - {n}" for n in recent]
        return "\n".join(parts)

    # -- internals --------------------------------------------------------
    def _paper(self, paper_id: str) -> Paper:
        with self._lock:
            paper = self._papers.get(paper_id)
        if paper is None:
            known = ", ".join(self._papers) or "none"
            raise KeyError(f"unknown paper_id {paper_id!r} (have: {known})")
        return paper

    @staticmethod
    def _unique(base: str, taken: dict[str, object]) -> str:
        if base not in taken:
            return base
        i = 2
        while f"{base}-{i}" in taken:
            i += 1
        return f"{base}-{i}"
