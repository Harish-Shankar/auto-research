"""The submit gate: validate and write the final LaTeX proof.

This is where the run's promise is enforced. The deliverable is a *self-contained*
document, and every load-bearing claim in it must be either Aristotle-verified or
openly declared as an assumption. ``submit_proof`` refuses anything else and
returns the reasons as a string, which lands back in the REPL as ordinary tool
output for the model to repair and resubmit.

Refusing rather than raising is deliberate: a raised exception would abort the
run, whereas a returned failure is a repair instruction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.context import ResearchContext, normalize_statement
from agent.events import EventBus, RunEvent

THEOREM_ENVS = ("theorem", "lemma", "corollary", "proposition", "claim")

_ENV_RX = re.compile(r"\\begin\{(?P<env>[a-zA-Z*]+)\}")
_LABEL_RX = re.compile(r"\\label\{(?P<label>[^}]+)\}")
_REF_RX = re.compile(r"\\(?:auto|c|C|eq|name)?ref\{(?P<refs>[^}]+)\}")
_INPUT_RX = re.compile(r"\\(?P<cmd>input|include|bibliography|addbibresource)\b")
_CITE_RX = re.compile(r"\\cite[a-zA-Z]*\{(?P<keys>[^}]+)\}")
_BIBITEM_RX = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{(?P<key>[^}]+)\}")


@dataclass
class ValidationReport:
    ok: bool
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        if self.ok and not self.warnings:
            return "Document passed all self-containment checks."
        parts: list[str] = []
        if self.problems:
            parts.append(
                "REJECTED. Fix these and call submit_proof again:\n"
                + "\n".join(f"  {i}. {p}" for i, p in enumerate(self.problems, 1))
            )
        if self.warnings:
            parts.append("Warnings:\n" + "\n".join(f"  - {w}" for w in self.warnings))
        return "\n\n".join(parts)


def _strip_comments(tex: str) -> str:
    """Drop LaTeX comments so they cannot satisfy or trip the checks."""
    out: list[str] = []
    for line in tex.splitlines():
        idx = 0
        while True:
            idx = line.find("%", idx)
            if idx == -1:
                break
            if idx > 0 and line[idx - 1] == "\\":
                idx += 1
                continue
            line = line[:idx]
            break
        out.append(line)
    return "\n".join(out)


def _env_counts(body: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m in _ENV_RX.finditer(body):
        env = m.group("env").rstrip("*").lower()
        counts[env] = counts.get(env, 0) + 1
    return counts


def validate_selfcontained(
    tex: str, research: ResearchContext | None = None
) -> ValidationReport:
    """Check that ``tex`` stands alone and rests only on settled claims."""
    problems: list[str] = []
    warnings: list[str] = []
    body = _strip_comments(tex)

    # 1. A complete, standalone document.
    if "\\documentclass" not in body:
        problems.append(
            "No \\documentclass. The output must be a complete standalone document, "
            "not a fragment."
        )
    if "\\begin{document}" not in body or "\\end{document}" not in body:
        problems.append("Missing \\begin{document} / \\end{document}.")

    # 2. Nothing pulled in from outside.
    for m in _INPUT_RX.finditer(body):
        problems.append(
            f"\\{m.group('cmd')} makes the document depend on an external file. "
            "Inline the content instead."
        )

    # 3. Every theorem-like environment needs a proof.
    counts = _env_counts(body)
    n_claims = sum(counts.get(env, 0) for env in THEOREM_ENVS)
    n_proofs = counts.get("proof", 0)
    if n_claims == 0:
        problems.append(
            "No theorem/lemma/corollary/proposition environment found. The "
            "deliverable is a proof document, so it must state what it proves."
        )
    elif n_proofs < n_claims:
        stated = ", ".join(
            f"{counts[e]} {e}" for e in THEOREM_ENVS if counts.get(e)
        )
        problems.append(
            f"{n_claims} stated results ({stated}) but only {n_proofs} proof "
            "environments. Every stated result needs a proof, or must be "
            "explicitly labelled as an assumption in the text."
        )

    # 4. Cross-references must resolve inside the document.
    labels = {m.group("label") for m in _LABEL_RX.finditer(body)}
    referenced: set[str] = set()
    for m in _REF_RX.finditer(body):
        referenced.update(r.strip() for r in m.group("refs").split(","))
    dangling = sorted(r for r in referenced - labels if r)
    if dangling:
        problems.append(
            "Dangling cross-references (no matching \\label in this document): "
            + ", ".join(dangling)
        )

    # 5. Citations need in-document bibitems.
    cited: set[str] = set()
    for m in _CITE_RX.finditer(body):
        cited.update(k.strip() for k in m.group("keys").split(","))
    bibitems = {m.group("key") for m in _BIBITEM_RX.finditer(body)}
    uncited = sorted(c for c in cited - bibitems if c)
    if uncited:
        problems.append(
            "Citations with no \\bibitem in this document: "
            + ", ".join(uncited)
            + ". Add a thebibliography environment with these entries."
        )

    # 6. No load-bearing claim may still be open.
    if research is not None:
        normalized_body = normalize_statement(body).lower()
        unsettled: list[str] = []
        for claim in research.claims():
            if claim.status in ("verified", "refuted", "assumed"):
                continue
            # Only claims the document actually leans on matter. Match by id
            # (a \label) or by a distinctive prefix of the statement text.
            # Both probes require a minimum length: a two-character claim_id
            # would match almost any document and gate submission spuriously.
            cid = claim.claim_id.lower()
            stmt = normalize_statement(claim.statement_latex).lower()
            probe = stmt[:60]
            id_hit = len(cid) >= 4 and cid in normalized_body
            text_hit = len(probe) > 25 and probe in normalized_body
            if id_hit or text_hit:
                unsettled.append(f"{claim.claim_id} ({claim.status})")
        if unsettled:
            problems.append(
                "The document relies on claims that are neither verified nor "
                "declared as assumptions: "
                + ", ".join(unsettled)
                + ". Either verify them with formalize_claim, or state them "
                "explicitly as assumptions in the text and mark them via "
                "research.set_status(claim_id, 'assumed')."
            )

        verified = research.verified_claims()
        if not verified:
            warnings.append(
                "No claim in this document was verified by Aristotle. The proof "
                "rests entirely on natural-language argument."
            )

    # 7. Soft checks.
    if len(body) < 500:
        warnings.append(
            f"Document is only {len(body)} characters; likely a stub rather than "
            "a complete self-contained proof."
        )

    return ValidationReport(ok=not problems, problems=problems, warnings=warnings)


class ProofWriter:
    """Validates a candidate proof, and on success writes the run artifacts."""

    def __init__(
        self,
        bus: EventBus,
        research: ResearchContext,
        run_dir: Path | str,
    ) -> None:
        self.bus = bus
        self.research = research
        self.run_dir = Path(run_dir)
        self.accepted_path: Path | None = None

    def submit_proof(self, tex: str) -> str:
        """Validate a self-contained LaTeX proof; write it out if it passes."""
        if not isinstance(tex, str) or not tex.strip():
            return "REJECTED. submit_proof takes a non-empty LaTeX string."

        report = validate_selfcontained(tex, self.research)
        if not report.ok:
            self.bus.emit(
                RunEvent(
                    "info",
                    f"submit_proof rejected ({len(report.problems)} problems)",
                    detail={"problems": report.problems},
                )
            )
            return report.render()

        paths = self.write_artifacts(tex)
        self.accepted_path = paths["proof"]
        self.bus.emit(
            RunEvent(
                "info",
                f"proof accepted -> {paths['proof']}",
                detail={"paths": {k: str(v) for k, v in paths.items()}},
            )
        )
        summary = report.render()
        return (
            f"ACCEPTED. Proof written to {paths['proof']}.\n"
            f"{len(self.research.verified_claims())} Aristotle-verified claims saved "
            f"to {paths['lean_dir']}.\n{summary}\n\n"
            "Now set answer['content'] to a short prose summary of the result and "
            "answer['ready'] = True to finish the run."
        )

    def write_artifacts(self, tex: str) -> dict[str, Path]:
        """Write proof.tex, the Lean sources, and a claim manifest."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        proof_path = self.run_dir / "proof.tex"
        proof_path.write_text(tex, encoding="utf-8")

        lean_dir = self.run_dir / "lean"
        lean_dir.mkdir(exist_ok=True)
        for claim in self.research.claims():
            if claim.lean_code:
                safe = re.sub(r"[^A-Za-z0-9_.-]", "_", claim.claim_id)
                (lean_dir / f"{safe}.lean").write_text(
                    f"-- claim: {claim.claim_id}\n"
                    f"-- status: {claim.status}\n"
                    f"-- statement: {claim.statement_latex}\n"
                    f"-- aristotle project: {claim.project_id}\n\n"
                    f"{claim.lean_code}\n",
                    encoding="utf-8",
                )

        manifest = self.run_dir / "claims.md"
        lines = [
            f"# Claims — {datetime.now():%Y-%m-%d %H:%M:%S}",
            "",
            f"Question: {self.research.question}",
            "",
        ]
        for claim in self.research.claims():
            lines += [
                f"## {claim.glyph} {claim.claim_id} ({claim.kind}, {claim.status})",
                "",
                f"{claim.statement_latex}",
                "",
            ]
            if claim.note:
                lines += [f"> {claim.note}", ""]
            if claim.project_id:
                lines += [f"Aristotle project: `{claim.project_id}`", ""]
        manifest.write_text("\n".join(lines), encoding="utf-8")

        return {"proof": proof_path, "lean_dir": lean_dir, "claims": manifest}


def make_latex_tools(writer: ProofWriter) -> dict[str, Any]:
    return {
        "submit_proof": {
            "tool": writer.submit_proof,
            "description": (
                "submit_proof(tex: str) -> str. Submit the final, SELF-CONTAINED LaTeX "
                "proof document. It is validated before being accepted: it must be a "
                "complete document (\\documentclass ... \\end{document}), must not use "
                "\\input/\\include/\\bibliography, must prove every result it states, must "
                "resolve every \\ref and \\cite internally, and must not rely on any claim "
                "that is still unverified. If validation fails you get the list of problems "
                "back as a string -- fix them and call submit_proof again. Only after it "
                "returns ACCEPTED should you set answer['ready'] = True."
            ),
        }
    }
