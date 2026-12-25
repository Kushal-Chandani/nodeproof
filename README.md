# nodeproof

**Turn a failed LangGraph run into a regression test you can trust.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Status: in development](https://img.shields.io/badge/status-in%20development-orange.svg)](#project-status)

When an agent goes wrong, the step that shows the error is often not the step that caused it.
nodeproof records a LangGraph run and replays it offline against your real node code. The goal
is to find the node at fault by experiment, write a pytest test for it, and open a pull request
with the evidence.

> [!IMPORTANT]
> nodeproof is in development and not on PyPI yet. Recording, replay, failure
> labelling, and test generation work today. Finding the faulty node and opening pull requests
> are [planned](#project-status).

## Contents

- [Project status](#project-status)
- [Installation](#installation)
- [Try the demo](#try-the-demo)
- [Use it with your own agent](#use-it-with-your-own-agent)
- [Commands](#commands)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [How accurate is the judge?](#how-accurate-is-the-judge)
- [Privacy and safety](#privacy-and-safety)
- [Limitations](#limitations)
- [Similar tools](#similar-tools)
- [Contributing](#contributing)
- [License](#license)

## Project status

| Stage | What it does | Command | Status |
|---|---|---|---|
| Capture | Record a run: nodes, routes, model and tool calls, errors, checkpoints | `capture` | Works |
| Replay | Rerun your node code offline against the recording | `verify` | Works |
| Flag failures | Exceptions, your own label, or a suggestion from Gemini | `mark`, `judge` | Works |
| Generate a test | Write a pytest file and check that it fails for the right reason | `generate`, `verify` | Works |
| Find the faulty node | Correct one node at a time from a checkpoint and see what fixes the run | `diagnose` | Planned |
| Open a pull request | Propose the test with its evidence, after you confirm | `pr` | Planned |

The design and its known risks are in [PLAN.md](PLAN.md).

## Installation

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and git.

To try nodeproof or work on it:

```bash
git clone https://github.com/Kushal-Chandani/nodeproof.git
cd nodeproof
uv sync
```

To add it to your own project:

```bash
uv add --dev "nodeproof @ git+https://github.com/Kushal-Chandani/nodeproof"
```

## Try the demo

The bundled demo is a refund agent with ten planted bugs. It runs offline with fake tools and a
scripted model, so it needs no API key.

```bash
uv run nodeproof demo                # run all ten faulty versions
uv run nodeproof demo --fixed        # run the corrected versions
uv run nodeproof demo c03            # look at one failure
```

The last command prints:

```text
c03  WRONG    resolution, refunds, error
  message:  I want a refund for ORD-1001. It arrived broken.
  path:     classify -> lookup_order -> check_policy -> decide
  expected: {"resolution":"refunded","refunds":[{"order_id":"ORD-1001","amount_cents":4000}],"approvals_requested":0,"error":null}
  actual:   {"resolution":null,"refunds":[],"approvals_requested":0,"error":"KeyError"}
  error:    KeyError('currency')
0 correct, 1 wrong (scripted model, offline)
```

The demo exits with code 1 when a run has the wrong outcome, so that is expected here.

## Use it with your own agent

**1. Provide a function that returns your graph before it is compiled.** nodeproof wraps the
nodes and adds its own checkpointer, so leave out `.compile()`.

```python
# my_agent.py
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import nodeproof


class State(TypedDict, total=False):
    city: str
    forecast: dict
    advice: str


@nodeproof.record_tool
def get_forecast(city: str) -> dict:
    return {"city": city, "temp_c": 4}  # imagine a real API call here


def look_up(state: State) -> State:
    return {"forecast": get_forecast(state["city"])}


def advise(state: State) -> State:
    return {"advice": "Take a coat" if state["forecast"]["temperature"] < 10 else "No coat"}


def build_graph() -> StateGraph:
    graph = StateGraph(State)
    graph.add_node("look_up", look_up)
    graph.add_node("advise", advise)
    graph.add_edge(START, "look_up")
    graph.add_edge("look_up", "advise")
    graph.add_edge("advise", END)
    return graph
```

LangChain chat models and tools are recorded automatically. Mark plain functions that call a
service with `@nodeproof.record_tool`, or `@nodeproof.record_model` if they call a model.

**2. Save the input that fails** as `input.json`:

```json
{"city": "Oslo"}
```

**3. Record the run.** This runs your agent for real, including its models and tools.

```bash
uv run nodeproof capture my_agent:build_graph --input input.json
```

The output looks like this, with your own run ID:

```text
Saved run 20261225-101500-3fa9c1
  outcome:  failed
  path:     look_up -> advise
  error:    KeyError: 'temperature'
  redacted: nothing found (best effort, check before sharing)
  replay:   matches the recording, offline
```

If your graph pauses with `interrupt()`, give each answer in its own JSON file with `--resume`.

**4. Replay it** as often as you like. Models and tools are answered from the recording.

```bash
uv run nodeproof verify 20261225-101500-3fa9c1
```

**5. Say what should have happened.** This matters most for runs that finish without an error
but do the wrong thing.

```bash
uv run nodeproof mark 20261225-101500-3fa9c1 --note "It should have advised taking a coat"
```

You can also ask Gemini for an opinion with `nodeproof judge RUN_ID`. Its verdict stays a
suggestion until you confirm it with `mark`.

**6. Write the test.** Name the node you think is at fault and what it should have done. Save
this as `expect.json`:

```json
{"kind": "state_value", "path": ["advice"], "equals": "Take a coat"}
```

```bash
uv run nodeproof generate 20261225-101500-3fa9c1 --node advise --expect expect.json
```

Without `--expect`, Gemini suggests the checks. Either way, nothing is saved until you agree. The
result is an ordinary pytest file in `tests/nodeproof/` with a small JSON fixture beside it. It
runs your real node, and is marked as a known failure until you fix the bug:

```python
@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="Known bug. Remove this marker with the fix.",
)
def test_advise_3fa9c1() -> None:
    result = CASE.run_node()
    assert result.state_value("advice") == "Take a coat"
```

**7. Check the test against your fix.** Give a branch, a commit, or a folder that has the fix.

```bash
uv run nodeproof verify tests/nodeproof/test_advise_3fa9c1.py --fixed-ref my-fix
```

It is verified only if it fails on your current code for the expected reason and passes on the
fixed code. An import error or an unrecorded call never counts as the expected failure.

## Commands

| Command | Purpose |
|---|---|
| `nodeproof capture [GRAPH] --input FILE [--resume FILE]...` | Run the agent and save a redacted recording |
| `nodeproof verify RUN_ID [--allow-tool NAME]...` | Replay offline and compare the outcome |
| `nodeproof generate RUN_ID --node NAME [--expect FILE] [--live]` | Write a test, after you confirm what it checks |
| `nodeproof verify TEST_FILE [--fixed-ref REF \| --fixed-path DIR]` | Check that a test fails now and passes once fixed |
| `nodeproof mark RUN_ID --note TEXT` | Label a run as a failure, and say what should have happened |
| `nodeproof mark RUN_ID --ok` | Label a run as correct |
| `nodeproof judge RUN_ID` | Ask Gemini whether the run went wrong |
| `nodeproof demo [CASE] [--fixed] [--export DIR]` | Run a demo case, or write its source to a folder |

Add `--help` to any command for its options. Recordings are saved in `.nodeproof/runs/`.
Add `.nodeproof/` to your `.gitignore`.

## Configuration

Everything in `nodeproof.toml` is optional. Put it in the folder you run nodeproof from.

```toml
graph = "my_agent:build_graph"        # so you can leave it out of `capture`
model = "gemini-3.5-flash-lite"       # this is the default
paths = ["."]                         # folders to import the graph from, such as "src"
description = """
What the agent is supposed to do. The judge missed fewer failures with this.
"""

[redact]
fields = ["loyalty_id"]               # extra field names to redact
patterns = ['EMP-\d+']                # extra regular expressions to redact
```

Only `judge`, `generate` without `--expect`, and live tests need a Gemini API key. Set `GEMINI_API_KEY` in your environment, or copy
[.env.example](.env.example) to `.env` in the same folder and fill it in.

> [!NOTE]
> In December 2026, the free tier allowed only 20 requests per day for `gemini-helium`. The
> default, `gemini-3.5-flash-lite`, allowed more than 100.

## How it works

```mermaid
flowchart LR
    agent["Your graph"] --> capture
    capture -->|redacted| run[("Saved run")]
    run --> verify["verify: replay offline"]
    run --> label["mark / judge"]
    label -.-> diagnose
    label --> generate
    diagnose -.-> generate
    generate -.-> pr["pr"]

    classDef planned stroke-dasharray: 5 5
    class diagnose,pr planned
```

Dashed steps are planned.

- **Capture** wraps every node and conditional edge, then records what goes in and out, along
  with each model call, tool call, error, and checkpoint. It then replays the run once and tells
  you if the result does not match.
- **Replay** runs your real node code but answers model and tool calls from the recording. If
  your code makes a call that was not recorded, replay stops with an error, even if your agent
  catches the exception. Real tools run only if you name them with `--allow-tool`.
- **A generated test** runs one real node from its saved state. Calls are answered from the
  fixture. Text from a trace only ever enters the test as an escaped literal, never as code.
- **The judge** must quote the trace exactly. If any quote is not in the trace, its verdict is
  rejected.

## How accurate is the judge?

Measured with `gemini-3.5-flash-lite` on 26 demo runs (10 failing, 16 correct), each judged twice:

| | With a description of the agent | Without |
|---|---|---|
| Missed failures | 2 of 20 | 7 of 20 |
| False positives | 0 of 32 | 2 of 32 |

Read these numbers with care:

- All runs come from one small demo agent, and its description was written with the bugs in mind.
  Expect worse results on real agents.
- The two misses with a description are the same bug: a manager approved a smaller refund, and
  the agent paid the full amount.

Gemini's replies are saved in the repository, so you can recompute the table without a key:

```bash
uv run python -m evals.judge_eval --reasons
```

## Which bugs can it write a test for?

For each of the ten demo bugs, the node and the check were written by hand, and the test was
verified against the corrected agent.

| Kind of bug | Verified | How |
|---|---|---|
| Code, tool arguments, routing, lost state | 8 of 8 | Offline |
| Prompt | 1 of 2 | 10 live runs before and after the fix |

- The prompt bug that worked failed 10 of 10 runs before the fix and 0 of 10 after. With ten runs,
  the 95% confidence interval for the fixed prompt is still 0% to 28%. Live tests estimate a
  failure rate. They do not prove a fix.
- The other prompt bug only happens with the scripted demo model. The real model answered
  correctly 10 of 10 times without the fix, so nodeproof rejected the test.
- When Gemini suggested the checks for the eight offline bugs, 5 of 8 were right. The other three
  were rejected when verified. This is why a person has to confirm them. The instructions to
  Gemini were improved once after seeing its first answers to these same bugs, so expect less on
  yours.

## Privacy and safety

- **Redaction happens before anything is saved.** API keys, tokens, emails, phone numbers, card
  numbers, and fields with names such as `password` or `full_name` are replaced. This is best
  effort. A name in free text is only caught if it also appears in one of those fields. Check a
  recording before you share it.
- **`judge` sends the redacted trace to Google.** nodeproof asks Google not to store the request.
  On the free tier, Google may still use it to improve its products.
- **Replay blocks network access and starting programs, but it is not a sandbox.** It does not
  stop your node code from writing to files or a local database.

## Limitations

- Async nodes, streaming model calls, `Send`, and several interrupts at the same time are not
  supported. nodeproof stops with an error when it meets one.
- Nodes that use the current time or random values may not replay. Capture tells you.
- A subgraph is recorded as a single node.
- Graph state must be something LangGraph can save in a checkpoint.
- A generated test covers one node, started from its saved state. It cannot check what later
  nodes do.
- Tools and models are answered from the recording, so a generated test cannot catch a bug inside
  a tool.
- Generated tests import `nodeproof.testing`, so your project needs nodeproof as a development
  dependency.
- Tests for a prompt bug call the real model. They carry the `live` marker and are skipped unless
  `NODEPROOF_LIVE` is set.
- Only tested on Windows so far.

## Similar tools

Based on each project's own documentation in December 2026:

| Tool | Consider it if you want to |
|---|---|
| [LangSmith Engine](https://docs.langchain.com/langsmith/engine) | Find recurring problems across production traces, and get pull requests that propose fixes |
| [Runtape](https://github.com/RehanMohammed985/runtape) | Find which part of the *context* led to a decision, with or without LangGraph |
| [Stepfork](https://github.com/utsab345/stepfork) | Record, replay, and export pytest tests today, with or without LangGraph |
| [TraceGuard AI](https://saurabh-oss.github.io/traceguard-ai/) | Turn monitoring alerts into pull requests that patch the code |

nodeproof has a narrower aim: to show by experiment which LangGraph *node* caused a failure, and
to propose a test, never a change to your application code. That part is still being built.

## Contributing

Bug reports, ideas, and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
