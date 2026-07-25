import threading

import pytest

from agent.budget import BudgetExceeded, RunBudget
from agent.context import ResearchContext, normalize_statement
from agent.events import EventBus, RunEvent

PAPER = """\
\\section{Introduction}
We study prophet inequalities with a fixed cost factor.
\\section{Preliminaries}
Let $X_1, \\dots, X_n$ be independent random variables.
The classical bound is $1/2$.
\\subsection{Open problems}
More general cost functions remain open.
"""


@pytest.fixture
def ctx() -> ResearchContext:
    c = ResearchContext("Extend prophet inequalities to fixed cost factors.")
    c.add_paper(title="Prophet Inequalities", text=PAPER, source="arxiv:2210.00655")
    return c


# -- papers ---------------------------------------------------------------
def test_sections_and_read(ctx):
    pid = "prophet-inequalities"
    assert "Introduction" in ctx.sections(pid)
    assert "Open problems" in ctx.sections(pid)

    out = ctx.read(pid, 1, 2)
    assert "Introduction" in out
    assert "fixed cost factor" in out
    # Line numbers are 1-indexed and inclusive on both ends.
    assert out.count("|") == 2


def test_sections_detects_pdf_style_headings():
    """Extracted PDF text has no markup -- headings are bare numbered lines."""
    text = "\n".join(
        [
            "[page 1]",
            "Abstract",
            "We prove a bound.",
            "1 Introduction",
            "Prophet inequalities are well studied.",
            "1.2 Our Results",
            "We show that the bound is tight.",
            "2 Discussion and Open Problems",
            "More general cost functions remain open.",
            "References",
        ]
    )
    c = ResearchContext("q")
    c.add_paper(title="Extracted", text=text, paper_id="p")
    found = [h for _n, h in c.get_paper("p").sections()]
    assert found == [
        "Abstract",
        "1 Introduction",
        "1.2 Our Results",
        "2 Discussion and Open Problems",
        "References",
    ]


def test_sections_does_not_mistake_prose_for_headings():
    """Numbered prose and ordinary sentences must not become headings."""
    text = "\n".join(
        [
            "3 of the 5 cases follow immediately from Lemma 2.",
            "We now consider the general setting, which is harder.",
            "1. this is a numbered list item that ends with a period.",
            "the bound is 2 log n, which is tight up to constants",
        ]
    )
    c = ResearchContext("q")
    c.add_paper(title="Prose", text=text, paper_id="p")
    assert c.get_paper("p").sections() == []


def test_read_past_end_is_not_an_error(ctx):
    assert "past end" in ctx.read("prophet-inequalities", 9999)


def test_grep_finds_and_reports_misses(ctx):
    hits = ctx.grep("independent")
    assert "prophet-inequalities:4" in hits
    assert "no matches" in ctx.grep("zzz-nonexistent")
    assert "bad regex" in ctx.grep("[unclosed")


def test_grep_context_lines(ctx):
    out = ctx.grep("classical bound", context=1)
    assert "independent random variables" in out


def test_unknown_paper_raises(ctx):
    with pytest.raises(KeyError, match="unknown paper_id"):
        ctx.read("nope")


# -- claims ---------------------------------------------------------------
def test_add_claim_dedupes_equivalent_statements(ctx):
    a = ctx.add_claim("lemma", "For all $n$,  $\\sum_{k=1}^n k = n(n+1)/2$.")
    b = ctx.add_claim("lemma", "For all $n$, $\\sum_{k=1}^n k = n(n+1)/2$")
    assert a == b, "whitespace/trailing-period variants must collapse to one claim"
    assert len(ctx.claims()) == 1


def test_distinct_claims_get_distinct_ids(ctx):
    a = ctx.add_claim("lemma", "Statement one.")
    b = ctx.add_claim("lemma", "Statement two.")
    assert a != b
    assert len(ctx.claims()) == 2


def test_status_transitions_and_open_claims(ctx):
    cid = ctx.add_claim("theorem", "Comparison sort needs $\\Omega(n \\log n)$.")
    assert ctx.open_claims()

    ctx.set_status(cid, "verified", note="Aristotle COMPLETE", lean_code="theorem foo")
    claim = ctx.get_claim(cid)
    assert claim.status == "verified"
    assert claim.lean_code == "theorem foo"
    assert not ctx.open_claims()
    assert ctx.verified_claims() == [claim]


def test_set_status_unknown_claim_is_reported_not_raised(ctx):
    assert "unknown claim_id" in ctx.set_status("nope", "verified")


def test_claims_table_and_summary_render(ctx):
    cid = ctx.add_claim("lemma", "A lemma.")
    ctx.set_status(cid, "verified")
    ctx.add_claim("lemma", "Another lemma.")
    table = ctx.claims_table()
    assert "✓" in table and "○" in table
    assert "1 conjectured" in table and "1 verified" in table

    ctx.add_note("tried induction, works")
    summary = ctx.summary()
    assert "Research question" in summary
    assert "prophet-inequalities" in summary
    assert "tried induction" in summary


def test_normalize_statement():
    assert normalize_statement(" x  =  1. ") == "x = 1"
    assert normalize_statement("a\n  b\tc") == "a b c"
    assert normalize_statement("same") == normalize_statement("  same.  ")


# -- concurrency ----------------------------------------------------------
def test_concurrent_claim_writes_are_consistent(ctx):
    """Distinct statements from many threads must all land, exactly once each."""
    n = 40
    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            cid = ctx.add_claim("lemma", f"Distinct statement number {i}.")
            ctx.set_status(cid, "verified", note=f"note {i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(ctx.claims()) == n
    assert len(ctx.verified_claims()) == n


def test_concurrent_dedupe_of_identical_statement(ctx):
    """The same statement raced from many threads must collapse to one claim."""
    ids: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        cid = ctx.add_claim("lemma", "The one true lemma.")
        with lock:
            ids.append(cid)

    threads = [threading.Thread(target=worker) for _ in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(set(ids)) == 1
    assert len(ctx.claims()) == 1


# -- budget ---------------------------------------------------------------
class _FakeModelUsage:
    def __init__(self, cost, tin, tout, calls):
        self.total_calls = calls
        self._cost, self._tin, self._tout = cost, tin, tout


class _FakeUsage:
    """Mirrors rlm's UsageSummary, whose totals are PROPERTIES, not methods.

    Getting this shape wrong is how a budget bug survived unit testing once
    already -- keep it faithful.
    """

    def __init__(self, cost=0.5, tin=100, tout=50, calls=1):
        self.model_usage_summaries = {"m": _FakeModelUsage(cost, tin, tout, calls)}
        self.total_cost = cost
        self.total_input_tokens = tin
        self.total_output_tokens = tout


def test_budget_accumulates_across_children():
    b = RunBudget(max_budget=2.0)
    for _ in range(3):
        b.record(_FakeUsage())
    totals = b.totals()
    assert totals.cost == pytest.approx(1.5)
    assert totals.input_tokens == 300
    assert totals.calls == 3
    assert b.remaining() == pytest.approx(0.5)


def test_budget_never_reports_negative_remaining():
    b = RunBudget(max_budget=1.0)
    b.record(_FakeUsage(cost=5.0))
    assert b.remaining() == 0.0
    with pytest.raises(BudgetExceeded):
        b.check()


def test_uncapped_budget_has_no_remaining_limit():
    b = RunBudget()
    b.record(_FakeUsage(cost=100.0))
    assert b.remaining() is None
    b.check()  # must not raise


def test_budget_record_ignores_none():
    b = RunBudget(max_budget=1.0)
    b.record(None)
    assert b.totals().cost == 0.0


def test_concurrent_budget_records():
    b = RunBudget()
    threads = [
        threading.Thread(target=lambda: b.record(_FakeUsage(cost=0.01)))
        for _ in range(100)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert b.totals().cost == pytest.approx(1.0)
    assert b.totals().calls == 100


# -- events ---------------------------------------------------------------
def test_bus_fans_out_and_survives_a_bad_subscriber():
    bus = EventBus()
    seen: list[RunEvent] = []

    bus.subscribe(lambda e: (_ for _ in ()).throw(ValueError("boom")))
    bus.subscribe(seen.append)

    bus.info("hello", extra=1)
    assert len(seen) == 1, "a raising subscriber must not block later subscribers"
    assert seen[0].kind == "info"
    assert seen[0].detail["extra"] == 1


def test_unsubscribe():
    bus = EventBus()
    seen: list[RunEvent] = []
    fn = bus.subscribe(seen.append)
    bus.info("one")
    bus.unsubscribe(fn)
    bus.info("two")
    assert len(seen) == 1
