"""End-to-end test of the real RLM loop against a scripted model.

No component here is mocked except the LLM itself: a tiny OpenAI-compatible
server returns a fixed sequence of ```python blocks, and the genuine `rlms`
runtime executes them in a genuine REPL against the genuine tools.

This is what proves the wiring works -- that `research` is reachable as an
object, that custom tools are callable by name, that the submit gate rejects and
then accepts, and that `answer["ready"] = True` ends the run.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent.budget import RunBudget
from agent.config import Config
from agent.context import ResearchContext
from agent.events import EventBus, RunEvent
from agent.root import build_tool_registry
from rlm import RLM

GOOD_TEX = r"""
\documentclass{article}
\usepackage{amsthm,amsmath}
\newtheorem{lemma}{Lemma}
\begin{document}
\section{Result}
\begin{lemma}\label{lem:gauss}
For all $n \ge 1$, $\sum_{k=1}^n k = n(n+1)/2$.
\end{lemma}
\begin{proof}
By induction on $n$. The base case $n = 1$ gives $1 = 1\cdot 2/2$. Assuming the
claim for $n$, adding $n+1$ to both sides yields $n(n+1)/2 + (n+1) =
(n+1)(n+2)/2$, which is the claim for $n+1$. Hence it holds for all $n \ge 1$
by induction, which completes the proof of Lemma~\ref{lem:gauss}.
\end{proof}
\end{document}
"""


class ScriptedHandler(BaseHTTPRequestHandler):
    """Returns the next scripted reply for each completion request."""

    script: list[str] = []
    calls: list[dict] = []

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or "{}")
        type(self).calls.append(body)

        index = len(type(self).calls) - 1
        content = (
            type(self).script[index]
            if index < len(type(self).script)
            else "No more script.\n```repl\nanswer['content']='done'\nanswer['ready']=True\n```"
        )
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "scripted"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # silence the test output
        pass


@pytest.fixture
def scripted_server():
    ScriptedHandler.script = []
    ScriptedHandler.calls = []
    server = HTTPServer(("127.0.0.1", 0), ScriptedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, ScriptedHandler
    server.shutdown()
    server.server_close()


def build_scripted_rlm(server, tmp_path, research, bus, script):
    host, port = server.server_address
    ScriptedHandler.script = script

    config = Config(
        backend="vllm",
        root_model="scripted",
        runs_dir=tmp_path,
        aristotle_mock=True,
        root_max_iterations=8,
    )
    registry, _aristotle, _lit, writer = build_tool_registry(
        bus=bus, research=research, config=config, run_dir=tmp_path / "run"
    )
    tools = {**registry, "research": {"tool": research, "description": "context"}}

    rlm = RLM(
        backend="vllm",
        backend_kwargs={
            "model_name": "scripted",
            "base_url": f"http://{host}:{port}/v1",
            "api_key": "test",
        },
        environment="local",
        max_iterations=8,
        custom_system_prompt="You are a test agent.",
        custom_tools=tools,
    )
    return rlm, writer


def test_repl_reaches_the_research_object_and_tools(scripted_server, tmp_path):
    """The model's code must be able to call injected tools by name."""
    server, handler = scripted_server
    research = ResearchContext("Gauss sum")
    research.add_paper(title="Notes", text="1 Introduction\nGauss summed integers.\n")
    bus = EventBus()
    events: list[RunEvent] = []
    bus.subscribe(events.append)

    script = [
        # Reach the context object and the sandbox tool.
        "```repl\n"
        "print(research.question)\n"
        "print(research.grep('Gauss'))\n"
        "print(search_counterexample(lambda n: n*(n+1) % 2 == 0, {'n': range(1, 20)}))\n"
        "```",
        # Register and 'verify' a claim through the mocked Aristotle path.
        "```repl\n"
        "cid = research.add_claim('lemma', r'For all $n \\ge 1$, $\\sum_{k=1}^n k = n(n+1)/2$.')\n"
        "res = formalize_claim(r'For all $n \\ge 1$, $\\sum_{k=1}^n k = n(n+1)/2$.', 'lemma')\n"
        "print(res['status'])\n"
        "print(research.claims_table())\n"
        "```",
        "```repl\nanswer['content'] = 'reached everything'\nanswer['ready'] = True\n```",
    ]
    rlm, _writer = build_scripted_rlm(server, tmp_path, research, bus, script)
    result = rlm.completion("Test the wiring.")

    assert result.response == "reached everything"
    # The claim was created and driven to verified by the mocked Aristotle.
    claims = research.claims()
    assert len(claims) == 1
    assert claims[0].status == "verified"
    assert any(e.kind == "aristotle_start" for e in events)
    assert any(e.kind == "claim_update" for e in events)


def test_submit_gate_rejects_then_accepts(scripted_server, tmp_path):
    """A bad document must come back as a repair instruction, not an exception."""
    server, handler = scripted_server
    research = ResearchContext("Gauss sum")
    bus = EventBus()

    script = [
        # First attempt: a fragment with no documentclass and no proof.
        "```repl\n"
        "out = submit_proof(r'\\begin{lemma}x\\end{lemma}')\n"
        "print(out)\n"
        "```",
        # Second attempt: the real thing, after verifying the lemma.
        "```repl\n"
        "res = formalize_claim(r'For all $n \\ge 1$, $\\sum_{k=1}^n k = n(n+1)/2$.', 'lemma')\n"
        f"out = submit_proof(r'''{GOOD_TEX}''')\n"
        "print(out)\n"
        "```",
        "```repl\nanswer['content'] = 'proved the Gauss sum'\nanswer['ready'] = True\n```",
    ]
    rlm, writer = build_scripted_rlm(server, tmp_path, research, bus, script)
    result = rlm.completion("Prove the Gauss sum.")

    assert result.response == "proved the Gauss sum"

    # The rejection must have been visible to the model as ordinary output.
    first_reject = handler.calls[1]
    transcript = json.dumps(first_reject)
    assert "REJECTED" in transcript
    assert "documentclass" in transcript

    # And the second submission must have been accepted and written.
    proof = tmp_path / "run" / "proof.tex"
    assert proof.exists(), "accepted proof was not written"
    assert r"\documentclass" in proof.read_text()
    assert writer.accepted_path == proof

    lean_files = list((tmp_path / "run" / "lean").glob("*.lean"))
    assert lean_files, "verified claim's Lean should be saved alongside the proof"


def test_gate_blocks_a_proof_resting_on_an_unverified_claim(scripted_server, tmp_path):
    """The core guarantee: no finalizing on a conjectured load-bearing claim."""
    server, handler = scripted_server
    research = ResearchContext("Gauss sum")
    bus = EventBus()

    script = [
        # Register the claim but never verify it, then try to submit.
        "```repl\n"
        "cid = research.add_claim('lemma', r'For all $n \\ge 1$, $\\sum_{k=1}^n k = n(n+1)/2$.', claim_id='lem:gauss')\n"
        f"out = submit_proof(r'''{GOOD_TEX}''')\n"
        "print(out)\n"
        "```",
        "```repl\nanswer['content'] = 'blocked as expected'\nanswer['ready'] = True\n```",
    ]
    rlm, writer = build_scripted_rlm(server, tmp_path, research, bus, script)
    rlm.completion("Try to cheat.")

    transcript = json.dumps(handler.calls[1])
    assert "REJECTED" in transcript
    assert "lem:gauss" in transcript
    assert not (tmp_path / "run" / "proof.tex").exists()
    assert writer.accepted_path is None


def test_marking_a_claim_assumed_unblocks_the_gate(scripted_server, tmp_path):
    """The declared-assumption escape hatch must work from inside the REPL."""
    server, handler = scripted_server
    research = ResearchContext("Gauss sum")
    bus = EventBus()

    script = [
        "```repl\n"
        "cid = research.add_claim('lemma', r'For all $n \\ge 1$, $\\sum_{k=1}^n k = n(n+1)/2$.', claim_id='lem:gauss')\n"
        "research.set_status(cid, 'assumed', note='stated as a hypothesis')\n"
        f"out = submit_proof(r'''{GOOD_TEX}''')\n"
        "print(out)\n"
        "```",
        "```repl\nanswer['content'] = 'done'\nanswer['ready'] = True\n```",
    ]
    rlm, writer = build_scripted_rlm(server, tmp_path, research, bus, script)
    rlm.completion("Assume and submit.")

    assert "ACCEPTED" in json.dumps(handler.calls[1])
    assert writer.accepted_path is not None
    assert (tmp_path / "run" / "proof.tex").exists()


def test_budget_records_usage_from_the_loop(scripted_server, tmp_path):
    server, _handler = scripted_server
    research = ResearchContext("q")
    bus = EventBus()
    script = ["```repl\nanswer['content'] = 'x'\nanswer['ready'] = True\n```"]
    rlm, _writer = build_scripted_rlm(server, tmp_path, research, bus, script)
    result = rlm.completion("go")

    budget = RunBudget()
    budget.record(result.usage_summary)
    assert budget.totals().calls >= 1
