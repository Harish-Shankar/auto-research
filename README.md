# auto-research

A research agent for theoretical computer science and mathematics, built on the
[Recursive Language Model](https://github.com/alexzhang13/rlm) architecture
([paper](https://arxiv.org/pdf/2512.24601)), with
[Aristotle](https://aristotle.harmonic.fun/) autoformalization wired into the
loop.

The deliverable of a run is a **single self-contained LaTeX document** containing
a complete proof, in which every load-bearing claim is either verified in Lean 4
by Aristotle or explicitly declared as an assumption.

## The idea

The RLM paper's move is to stop cramming a long prompt into a context window and
instead put it in a REPL, so the model can slice, grep and recursively query it.
This project applies that one level up.

The REPL here holds a **`ResearchContext`**: ingested papers, a claim graph with
verification status, and Aristotle-verified Lean. The root agent and every
subagent share one instance. A subagent is not handed 80,000 characters of a
paper — it is handed a *handle*, and pages in what it needs:

```python
research.sections("arxiv-2210-00655")        # headings with line numbers
research.grep(r"prophet.*IID", context=2)    # find the relevant passage
research.read("arxiv-2210-00655", 452, 490)  # read only those lines
```

A lemma verified inside `prove_lemma` is immediately visible to the root and to
sibling subagents, because they are all reading and writing the same object.

## Architecture

```
                      root RLM  (ROOT_MODEL)
                          │  shares ──▶ ResearchContext ◀── shares
      ┌───────────────────┼───────────────────┐
      ▼                   ▼                   ▼
survey_literature    prove_lemma      hunt_counterexample     ← typed subagents
 arxiv, web,          aristotle,        sympy sweeps,            (SUB_MODEL)
 pdf ingest           loogle, sympy     aristotle (negation)
      └───────────────────┴───────────────────┘
                          │
                    submit_proof  ← validates, then writes runs/<ts>/proof.tex
```

Three design decisions worth calling out:

**Typed roles, not generic recursion.** Each subagent is a separately
constructed `RLM` with its own system prompt, model tier and toolset, injected
into the parent's REPL as a named tool. `rlms`' built-in `rlm_query` clones the
parent's configuration wholesale, which is exactly what we did not want. The
cost is that budget no longer aggregates automatically, so `agent/budget.py`
does it explicitly.

**Aristotle calls block.** No timeout. A proof is not something to continue past,
and Aristotle jobs can run for hours. The run is parked while one is in flight —
see Limitations. To keep the wait legible, the wrapper consumes Aristotle's SSE
event stream (`THINKING`, `PROVING`, `RUNNING_LEAN`, …) and republishes it to the
TUI, with status polling as the correctness backstop when the stream drops.

**The submit gate.** `submit_proof` refuses a document that is not self-contained
or that leans on an unsettled claim, and returns the reasons as a string so the
model repairs and resubmits. Refusing rather than raising is deliberate: a
returned failure is a repair instruction, an exception would end the run.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env     # fill in GEMINI_API_KEY and ARISTOTLE_API_KEY
```

Provider model ids move fast — set `ROOT_MODEL` / `SUB_MODEL` in `.env` rather
than editing code. Any `rlms` backend works
(`RLM_BACKEND=gemini|openai|anthropic|openrouter|…`).

## Running

```bash
uv run python main.py                              # TUI
uv run python main.py -q "Prove that ..."          # headless
uv run python main.py -q "..." --arxiv 2210.00655  # with a source attached
uv run python main.py --mock-aristotle             # no Aristotle key needed
```

In the TUI, attach sources before asking the question:

```
/arxiv 2210.00655           attach an arXiv paper
/pdf https://.../paper.pdf  attach any PDF
/sources                    list what is attached
```

The left pane is the live claim tree (`○` conjectured · `⟳` in flight ·
`✓` verified · `✗` refuted · `!` failed · `~` assumed); the centre is the
transcript with subagent frames indented under the root; the bottom bar shows
elapsed time, spend, and whatever is currently blocking, with its own timer.

### Example prompts

1. **Single lemma, end to end**

   `Show that any comparison-based sorting algorithm requires Omega(n log n) comparisons in the worst case.`

2. **With a source**

   ```bash
   uv run python main.py --arxiv 2210.00655 \
     -q "Section 2 lists open problems; take the one about more general cost
         functions and prove a bound for a fixed cost factor c > 1 in the
         general (non-IID) prophet setting."
   ```

## Output

```
runs/<timestamp>/
  proof.tex          the self-contained document (only written once accepted)
  claims.md          every claim, its status, and its Aristotle project id
  lean/*.lean        Aristotle-verified Lean, one file per claim
  aristotle/         raw result archives per project
  trajectory/        RLMLogger trace, loadable in the upstream rlm visualizer
```

## Tests

```bash
uv run pytest -q
```

Covers the context (including concurrent writes and dedupe), budget accounting,
the Aristotle wrapper against mock mode plus its stream-drop/reconnect logic,
tar extraction, the LaTeX validator against good and bad fixtures, and the TUI
through Textual's pilot harness. The live Aristotle path has its own script:

```bash
uv run python scripts/smoke_aristotle.py
```

## Limitations

- **No way to abandon an in-flight Aristotle call** short of quitting. Blocking
  without a timeout is a deliberate choice; the consequence is that one hard
  lemma can park a run for a long time. The poll loop is structured so adding a
  cap is a small change.
- **No mid-run redirection.** The run is serial and blocking; there is no queue
  or side channel for steering it once started.
- **The REPL is unsandboxed** (`environment="local"`, same process). `rlms`
  supports `docker`/`modal`/`e2b`, but the shared context object would then have
  to cross a process boundary.
- Single run per app instance; no persistence across restarts.
- The refuted/verified distinction partly relies on reading Aristotle's
  natural-language summary. The verdict is reported alongside that summary
  verbatim, and a "verified" result with no Lean source is downgraded to failed.
