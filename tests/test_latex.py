import pytest

from agent.context import ResearchContext
from agent.events import EventBus
from tools.latex import (
    ProofWriter,
    _strip_comments,
    make_latex_tools,
    validate_selfcontained,
)

GOOD = r"""
\documentclass{article}
\usepackage{amsthm,amsmath}
\newtheorem{lemma}{Lemma}
\begin{document}
\section{Result}
\begin{lemma}\label{lem:sum}
For all $n \ge 1$, $\sum_{k=1}^n k = n(n+1)/2$.
\end{lemma}
\begin{proof}
Induction on $n$. The base case $n=1$ is immediate. For the step, add $n+1$
to both sides of the inductive hypothesis and simplify. This establishes the
identity for every natural number, completing the argument in full detail.
\end{proof}
By Lemma~\ref{lem:sum} the partial sums grow quadratically, as claimed in
\cite{knuth}.
\begin{thebibliography}{9}
\bibitem{knuth} D. Knuth. The Art of Computer Programming, 1968.
\end{thebibliography}
\end{document}
"""

MISSING_PROOF = r"""
\documentclass{article}
\begin{document}
\begin{theorem}\label{thm:a}
Every graph has a vertex.
\end{theorem}
\begin{lemma}\label{lem:b}
Every tree is a graph.
\end{lemma}
\begin{proof} Trivial. \end{proof}
\end{document}
"""

DANGLING_REF = r"""
\documentclass{article}
\begin{document}
\begin{theorem}\label{thm:here}
A statement.
\end{theorem}
\begin{proof} By Lemma~\ref{lem:nowhere}, done. \end{proof}
\end{document}
"""

EXTERNAL_INPUT = r"""
\documentclass{article}
\begin{document}
\input{preamble}
\begin{theorem}\label{t}A statement.\end{theorem}
\begin{proof}Done.\end{proof}
\bibliography{refs}
\end{document}
"""


@pytest.fixture
def research():
    return ResearchContext("test question")


# -- the happy path -------------------------------------------------------
def test_good_document_passes(research):
    cid = research.add_claim("lemma", r"For all $n \ge 1$, $\sum_{k=1}^n k = n(n+1)/2$.")
    research.set_status(cid, "verified", lean_code="theorem s : True := trivial")
    report = validate_selfcontained(GOOD, research)
    assert report.ok, report.problems
    assert not report.warnings


# -- fixture: missing proof ----------------------------------------------
def test_missing_proof_is_rejected(research):
    report = validate_selfcontained(MISSING_PROOF, research)
    assert not report.ok
    assert any("2 stated results" in p and "1 proof" in p for p in report.problems)


# -- fixture: dangling ref ------------------------------------------------
def test_dangling_ref_is_rejected(research):
    report = validate_selfcontained(DANGLING_REF, research)
    assert not report.ok
    assert any("lem:nowhere" in p for p in report.problems)


# -- fixture: external dependencies --------------------------------------
def test_external_input_and_bibliography_rejected(research):
    report = validate_selfcontained(EXTERNAL_INPUT, research)
    assert not report.ok
    joined = " ".join(report.problems)
    assert "\\input" in joined
    assert "\\bibliography" in joined


# -- fixture: unverified load-bearing claim ------------------------------
def test_document_relying_on_a_conjectured_claim_is_rejected(research):
    cid = research.add_claim(
        "lemma",
        "Every submodular prophet instance admits a threshold policy achieving one half.",
        claim_id="lem:threshold",
    )
    assert research.get_claim(cid).status == "conjectured"

    tex = GOOD.replace("\\section{Result}", "\\section{Result}\nWe use lem:threshold here.")
    report = validate_selfcontained(tex, research)
    assert not report.ok
    assert any("lem:threshold" in p for p in report.problems)


def test_declaring_the_claim_assumed_unblocks_submission(research):
    cid = research.add_claim("lemma", "A hard unproved lemma.", claim_id="lem:hard")
    tex = GOOD.replace("\\section{Result}", "\\section{Result}\nWe assume lem:hard.")

    assert not validate_selfcontained(tex, research).ok
    research.set_status(cid, "assumed", note="stated as a hypothesis")
    assert validate_selfcontained(tex, research).ok


def test_short_claim_ids_do_not_spuriously_gate(research):
    """A two-character id would substring-match almost any document."""
    research.add_claim("lemma", "Some unrelated open lemma.", claim_id="a")
    cid = research.add_claim("lemma", r"For all $n \ge 1$, $\sum_{k=1}^n k = n(n+1)/2$.")
    research.set_status(cid, "verified", lean_code="x")
    report = validate_selfcontained(GOOD, research)
    assert report.ok, report.problems


def test_unrelated_open_claims_do_not_block(research):
    """Only claims the document actually leans on should gate submission."""
    research.add_claim("lemma", "Some abandoned side lemma nobody used.", claim_id="lem:unused")
    cid = research.add_claim("lemma", r"For all $n \ge 1$, $\sum_{k=1}^n k = n(n+1)/2$.")
    research.set_status(cid, "verified", lean_code="x")
    report = validate_selfcontained(GOOD, research)
    assert report.ok, report.problems


# -- other checks ---------------------------------------------------------
def test_fragment_without_documentclass_rejected(research):
    report = validate_selfcontained(r"\begin{lemma}x\end{lemma}", research)
    assert not report.ok
    assert any("documentclass" in p for p in report.problems)


def test_no_theorem_environment_rejected(research):
    tex = r"\documentclass{article}\begin{document}Just prose.\end{document}"
    report = validate_selfcontained(tex, research)
    assert any("No theorem" in p for p in report.problems)


def test_uncited_bibitem_rejected(research):
    tex = GOOD.replace(r"\bibitem{knuth} D. Knuth. The Art of Computer Programming, 1968.", "")
    report = validate_selfcontained(tex, research)
    assert any("knuth" in p for p in report.problems)


def test_warns_when_nothing_was_verified(research):
    cid = research.add_claim("lemma", r"For all $n \ge 1$, $\sum_{k=1}^n k = n(n+1)/2$.")
    research.set_status(cid, "assumed")
    report = validate_selfcontained(GOOD, research)
    assert report.ok
    assert any("verified by Aristotle" in w for w in report.warnings)


def test_comments_are_stripped(research):
    assert _strip_comments("a % comment\nb") == "a \nb"
    assert _strip_comments(r"50\% of cases") == r"50\% of cases"
    commented = GOOD.replace(r"\begin{proof}", "% \\begin{proof}\n\\begin{proof}")
    assert validate_selfcontained(commented, research).ok


def test_starred_environments_count(research):
    tex = GOOD.replace(r"\begin{lemma}", r"\begin{lemma*}").replace(
        r"\end{lemma}", r"\end{lemma*}"
    )
    report = validate_selfcontained(tex, research)
    assert not any("stated results" in p for p in report.problems)


# -- the writer -----------------------------------------------------------
def test_submit_writes_artifacts(tmp_path, research):
    cid = research.add_claim("lemma", r"For all $n \ge 1$, $\sum_{k=1}^n k = n(n+1)/2$.")
    research.set_status(
        cid, "verified", lean_code="theorem s : True := trivial", project_id="p1"
    )
    writer = ProofWriter(EventBus(), research, tmp_path / "run")
    out = writer.submit_proof(GOOD)

    assert out.startswith("ACCEPTED")
    proof = tmp_path / "run" / "proof.tex"
    assert proof.exists()
    assert r"\documentclass" in proof.read_text()

    lean_files = list((tmp_path / "run" / "lean").glob("*.lean"))
    assert len(lean_files) == 1
    body = lean_files[0].read_text()
    assert "theorem s" in body
    assert "status: verified" in body
    assert "p1" in body

    manifest = (tmp_path / "run" / "claims.md").read_text()
    assert "test question" in manifest
    assert "✓" in manifest


def test_rejected_submission_writes_nothing(tmp_path, research):
    writer = ProofWriter(EventBus(), research, tmp_path / "run")
    out = writer.submit_proof(MISSING_PROOF)
    assert out.startswith("REJECTED")
    assert not (tmp_path / "run" / "proof.tex").exists()
    assert writer.accepted_path is None


def test_empty_submission_rejected(tmp_path, research):
    writer = ProofWriter(EventBus(), research, tmp_path / "run")
    assert "non-empty" in writer.submit_proof("   ")
    assert "non-empty" in writer.submit_proof(None)


def test_rejection_message_is_actionable(tmp_path, research):
    writer = ProofWriter(EventBus(), research, tmp_path / "run")
    out = writer.submit_proof(EXTERNAL_INPUT)
    assert "call submit_proof again" in out
    assert "1." in out  # numbered, so the model can work through them


def test_tool_description_mentions_the_gate(tmp_path, research):
    writer = ProofWriter(EventBus(), research, tmp_path / "run")
    tools = make_latex_tools(writer)
    desc = tools["submit_proof"]["description"]
    assert "SELF-CONTAINED" in desc
    assert "ACCEPTED" in desc
