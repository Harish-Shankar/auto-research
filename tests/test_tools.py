from math import comb

import pytest

from agent.context import ResearchContext
from agent.events import EventBus
from tools.arxiv import LiteratureClient, extract_pdf_text, normalize_arxiv_id
from tools.loogle import _format_hits
from tools.sandbox import SandboxTools
from tools.websearch import WebSearchClient, _strip_html


@pytest.fixture
def bus():
    return EventBus()


# -- loogle formatting ----------------------------------------------------
def test_format_hits_renders_names_types_modules():
    data = {
        "count": 2,
        "header": "Found 2 declarations.",
        "hits": [
            {
                "name": "Nat.add_comm",
                "type": " (n m : ℕ) : n + m = m + n",
                "module": "Init.Data.Nat.Basic",
                "doc": "Addition is commutative.\n\nMore detail.",
            },
            {"name": "Nat.add_assoc", "type": "", "module": "", "doc": None},
        ],
    }
    out = _format_hits(data, limit=10)
    assert "Nat.add_comm" in out
    assert "n + m = m + n" in out
    assert "Init.Data.Nat.Basic" in out
    assert "Addition is commutative." in out
    assert "More detail." not in out, "only the first doc paragraph should be shown"


def test_format_hits_reports_truncation():
    data = {"count": 50, "hits": [{"name": f"L{i}"} for i in range(50)]}
    out = _format_hits(data, limit=3)
    assert "47 more results" in out


def test_format_hits_handles_empty_and_garbage():
    assert "No matching" in _format_hits({"hits": []}, 5)
    assert "No matching" in _format_hits({}, 5)
    assert "header text" in _format_hits({"hits": "not a list", "header": "header text"}, 5)


# -- arxiv helpers --------------------------------------------------------
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2210.00655", "2210.00655"),
        ("arXiv:2210.00655v2", "2210.00655"),
        ("https://arxiv.org/abs/2210.00655", "2210.00655"),
        ("https://arxiv.org/pdf/2512.24601v1", "2512.24601"),
        ("http://arxiv.org/abs/2512.24601", "2512.24601"),
    ],
)
def test_normalize_arxiv_id(raw, expected):
    assert normalize_arxiv_id(raw) == expected


def test_normalize_arxiv_id_rejects_nonsense():
    assert normalize_arxiv_id("not-an-id") is None
    assert normalize_arxiv_id("") is None


def test_load_arxiv_rejects_bad_id(bus):
    client = LiteratureClient(bus, ResearchContext("q"))
    assert "does not look like" in client.load_arxiv("banana")


def test_extract_pdf_text_survives_garbage():
    assert extract_pdf_text(b"not a pdf at all") == ""


# -- sandbox: counterexample search --------------------------------------
def test_finds_a_real_counterexample(bus):
    s = SandboxTools(bus)
    # False: n^2 >= 2^n fails at n = 1 and for n >= 5.
    out = s.search_counterexample(lambda n: n**2 >= 2**n, {"n": range(1, 12)})
    assert "FALSE" in out
    assert "COUNTEREXAMPLE" in out


def test_reports_no_counterexample_as_evidence_not_proof(bus):
    s = SandboxTools(bus)
    # True for all 0 <= k <= n: Pascal's rule.
    out = s.search_counterexample(
        lambda n, k: comb(n + 1, k + 1) == comb(n, k) + comb(n, k + 1),
        {"n": range(0, 12), "k": range(0, 12)},
    )
    assert "EVIDENCE, NOT PROOF" in out
    assert "COUNTEREXAMPLE" not in out


def test_predicate_exception_is_reported_not_raised(bus):
    s = SandboxTools(bus)
    # Returns True until n == 3, where it raises rather than returning False.
    out = s.search_counterexample(lambda n: 1 / (n - 3) != 0, {"n": range(1, 8)})
    assert "ERROR" in out
    assert "ZeroDivisionError" in out
    assert "COUNTEREXAMPLE" not in out


def test_max_checks_stops_early_and_says_so(bus):
    s = SandboxTools(bus)
    out = s.search_counterexample(lambda n: True, {"n": range(10_000)}, max_checks=50)
    assert "stopped early" in out
    assert "Checked 50" in out
    assert "Weak evidence" in out


def test_multiple_variables_sweep_the_product(bus):
    s = SandboxTools(bus)
    out = s.search_counterexample(
        lambda a, b: a + b == b + a, {"a": range(5), "b": range(5)}
    )
    assert "Checked 25 of 25" in out


def test_empty_ranges_is_rejected(bus):
    assert "at least one variable" in SandboxTools(bus).search_counterexample(lambda: True, {})


def test_witness_cap_is_respected(bus):
    s = SandboxTools(bus)
    out = s.search_counterexample(lambda n: False, {"n": range(100)}, max_witnesses=3)
    assert out.count("COUNTEREXAMPLE") == 3


# -- sandbox: symbolic identities ----------------------------------------
def test_true_identity(bus):
    out = SandboxTools(bus).check_identity("n*(n+1)/2", "Sum(k, (k, 1, n)).doit()", "n k")
    assert "IDENTITY HOLDS" in out


def test_false_identity(bus):
    out = SandboxTools(bus).check_identity("n**2", "n**2 + 1", "n")
    assert "NOT AN IDENTITY" in out


def test_single_symbol_works(bus):
    out = SandboxTools(bus).check_identity("(x+1)**2", "x**2 + 2*x + 1", "x")
    assert "IDENTITY HOLDS" in out


def test_malformed_expression_is_reported(bus):
    out = SandboxTools(bus).check_identity("n*(", "n", "n")
    assert "Could not evaluate" in out


# -- websearch ------------------------------------------------------------
def test_backend_selection(bus, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    assert WebSearchClient(bus).backend == "duckduckgo"

    monkeypatch.setenv("BRAVE_API_KEY", "k")
    assert WebSearchClient(bus).backend == "brave"

    monkeypatch.setenv("TAVILY_API_KEY", "k")
    assert WebSearchClient(bus).backend == "tavily", "tavily should win when both are set"


def test_strip_html():
    assert _strip_html("<b>Prophet</b> &amp; inequality") == "Prophet & inequality"
    assert _strip_html("") == ""


def test_search_failure_returns_a_message(bus, monkeypatch):
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("no network")

    monkeypatch.setattr(httpx, "post", boom)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    out = WebSearchClient(bus).search("anything")
    assert "Web search failed" in out
