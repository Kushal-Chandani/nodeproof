# nodeproof

**Turn a failed LangGraph run into a regression test you can trust.**

[![CI](https://github.com/Kushal-Chandani/nodeproof/actions/workflows/ci.yml/badge.svg)](https://github.com/Kushal-Chandani/nodeproof/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#limitations)

When an agent goes wrong, the step that shows the error is often not the step that caused it.
nodeproof records a LangGraph run, corrects one node at a time to see which correction fixes the
run, and writes a pytest test for that node. It checks that the test fails for the right reason
and passes once the bug is fixed, then opens a pull request with the evidence.

> [!NOTE]
> nodeproof is an alpha release and not on PyPI yet. Install it from GitHub as shown below.

## Contents

- [Quickstart](#quickstart)
- [Use it with your own agent](#use-it-with-your-own-agent)
- [Commands](#commands)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Results](#results)
- [Privacy and safety](#privacy-and-safety)
- [Limitations](#limitations)
- [Similar tools](#similar-tools)
- [Contributing](#contributing)
- [License](#license)

## Quickstart

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and git. The demo runs offline
and needs no API key.

```bash
git clone https://github.com/Kushal-Chandani/nodeproof.git
cd nodeproof
uv sync
uv run nodeproof demo
```

The demo takes a refund agent with a planted bug through the whole pipeline. The agent crashes in
`issue_refund`, and Gemini, asked directly, blames that node. The experiments show otherwise:

```text
=== 2. diagnose: correct one node at a time, and see what fixes the run
  ...
  lookup_order: fixed
      came out right: 3 of 3 with the correction, 0 of 3 without
  issue_refund: not fixed
  ...
  Asked directly, without experiments, Gemini blamed: issue_refund
  Node at fault, by experiment: lookup_order
```

It then prints the test, the result of checking it, and the pull request it would propose. The
demo's tools and agent model are fakes, and Gemini's replies were recorded earlier.

There are ten planted bugs in total. `uv run nodeproof demo --all` runs every faulty agent, and
`uv run nodeproof demo c05` shows one of them. Both exit with code 1, because the agent's outcome
is wrong.

## Use it with your own agent

Add nodeproof to your project:

```bash
uv add --dev "nodeproof @ git+https://github.com/Kushal-Chandani/nodeproof"
```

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
    take_coat: bool


@nodeproof.record_tool
def get_forecast(city: str) -> dict:
    return {"city": city, "temp_c": 4}  # imagine a real API call here


def look_up(state: State) -> State:
    return {"forecast": get_forecast(state["city"])}


def advise(state: State) -> State:
    return {"take_coat": state["forecast"]["temperature"] < 10}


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

**6. Find the node at fault.** Say what the whole run should have done. Save this as
`expect.json`:

```json
{"kind": "state_value", "path": ["take_coat"], "equals": true}
```

Check decisions, such as a value, a route, or a tool call. Do not check exact wording, because a
corrected run can word things differently and still be right.

```bash
uv run nodeproof diagnose 20261225-101500-3fa9c1 --expect expect.json
```

This needs a [Gemini API key](#configuration). Without `--expect`, Gemini suggests the checks and
you confirm them. A corrected run can need answers that were never recorded. nodeproof then stops
and tells you what to allow: `--allow-tool NAME` really runs that tool, and `--live-model` lets
your agent call its real models. `--max-calls` is a hard limit on model calls.

If you already know which node is at fault, skip this step and use `--node` in the next one.

**7. Write the test.**

```bash
uv run nodeproof generate 20261225-101500-3fa9c1
```

You see what the test will check, and nothing is saved until you agree. To choose the checks
yourself, use `--expect`. The result is an ordinary pytest file in `tests/nodeproof/` with a JSON
fixture beside it. It runs your real node, and is marked as a known failure until you fix the bug:

```python
@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="Known bug. Remove this marker with the fix.",
)
def test_advise_3fa9c1() -> None:
    result = CASE.run_node()
    assert result.state_value("take_coat") is True
```

**8. Check the test against your fix.** Give a branch, a commit, or a folder that has the fix.

```bash
uv run nodeproof verify tests/nodeproof/test_advise_3fa9c1.py --fixed-ref my-fix
```

It is verified only if it fails on your current code for the expected reason and passes on the
fixed code. An import error or an unrecorded call never counts as the expected failure. If you
have no fix yet, leave out `--fixed-ref`. The test then runs with the diagnosed node's output
corrected, which is weaker evidence and is labelled that way.

**9. Propose it.** This prints the exact files and pull request text, and sends nothing:

```bash
uv run nodeproof pr 20261225-101500-3fa9c1
```

Add `--create` to open the pull request with the [GitHub CLI](https://cli.github.com/). It asks
first. The pull request holds only the test, its fixture, and the evidence, never a change to your
application code.

## Commands

| Command | Purpose |
|---|---|
| `nodeproof capture [GRAPH] --input FILE [--resume FILE]...` | Run the agent and save a redacted recording |
| `nodeproof verify RUN_ID [--allow-tool NAME]...` | Replay offline and compare the outcome |
| `nodeproof diagnose RUN_ID [--expect FILE] [--allow-tool NAME]... [--live-model] [--max-calls N]` | Find the node at fault by experiment |
| `nodeproof generate RUN_ID [--node NAME] [--expect FILE] [--live]` | Write a test, after you confirm what it checks |
| `nodeproof verify TEST_FILE [--fixed-ref REF \| --fixed-path DIR]` | Check that a test fails now and passes once fixed |
| `nodeproof mark RUN_ID --note TEXT` | Label a run as a failure, and say what should have happened |
| `nodeproof mark RUN_ID --ok` | Label a run as correct |
| `nodeproof judge RUN_ID` | Ask Gemini whether the run went wrong |
| `nodeproof pr RUN_ID [--create]` | Show the pull request, or open it after you confirm |
| `nodeproof demo` | Run the whole pipeline on a bundled agent, offline |
| `nodeproof demo CASE [--fixed] [--export DIR]` | Run one demo bug, or write its source to a folder |

Add `--help` to any command for its options. Recordings are saved in `.nodeproof/runs/`.
Add `.nodeproof/` to your `.gitignore`.

## Configuration

Everything in `nodeproof.toml` is optional. Put it in the folder you run nodeproof from.

```toml
graph = "my_agent:build_graph"        # so you can leave it out of `capture`
model = "gemini-3.5-flash-lite"       # this is the default
paths = ["."]                         # folders to import the graph from, such as "src"
description = """
What the agent is supposed to do. The judge and the diagnosis work better with this.
"""

[redact]
fields = ["loyalty_id"]               # extra field names to redact
patterns = ['EMP-\d+']                # extra regular expressions to redact
```

`judge` and `diagnose` need a Gemini API key, and so does any command that has to suggest checks. Set `GEMINI_API_KEY` in your environment, or copy
[.env.example](.env.example) to `.env` in the same folder and fill it in.

> [!NOTE]
> In December 2026, the free tier allowed 500 requests per day for the default model,
> `gemini-3.5-flash-lite`, and 20 for `gemini-helium`. A diagnosis uses about 5 to 12.

## How it works

```mermaid
flowchart LR
    agent["Your graph"] --> capture
    capture -->|redacted| run[("Saved run and<br/>checkpoints")]
    run --> label["mark / judge"]
    label --> diagnose
    subgraph diagnose["diagnose"]
        direction TB
        rank["Rank suspects:<br/>rules and Gemini"] --> fork["Continue from the checkpoint before<br/>a node, with and without a correction"]
        fork --> pick["Earliest correction<br/>that fixes the run"]
    end
    diagnose --> generate["generate: pytest test<br/>and fixture"]
    generate --> verify["verify: fails now,<br/>passes once fixed"]
    verify --> pr["pr: dry run, then<br/>your confirmation"]
```

- **Capture** wraps every node and conditional edge, then records what goes in and out, along
  with each model call, tool call, error, and checkpoint. It then replays the run once and tells
  you if the result does not match.
- **Replay** runs your real node code but answers model and tool calls from the recording. If
  your code makes a call that was not recorded, replay stops with an error, even if your agent
  catches the exception. Real tools run only if you name them with `--allow-tool`.
- **Diagnosis** tests up to five suspects. For each, Gemini sees what that node knew and what
  simple rules noticed about it, but not what the right outcome was. It says what the node should
  have done, or that it did its job. nodeproof then continues the run from the checkpoint before
  the node, with the correction and without. If the run also comes out right without it, the
  experiment proves nothing and is reported as inconclusive. When a real model is involved, each
  side runs three times. A later node can hide a mistake, so the earliest node whose correction
  works every time is chosen, and all that worked are listed.
- **A generated test** runs one real node from its saved state. Calls are answered from the
  fixture. Text from a trace only ever enters the test as an escaped literal, never as code.
- **The judge** must quote the trace exactly. If any quote is not in the trace, its verdict is
  rejected.

## Results

Everything here was measured with `gemini-3.5-flash-lite` on one small demo agent, by the same
person who wrote the bugs. Expect worse results on real agents. Gemini's replies are saved in the
repository, so you can recompute the results without an API key, apart from the live prompt tests.

### Finding the node at fault

Each bug was diagnosed twice. The baseline is Gemini's own first answer, given the same trace,
description, and expected outcome, but no experiments.

| | nodeproof | Just asking Gemini |
|---|---|---|
| **Ten demo bugs, used to improve the method** | | |
| Right node named | 17 of 20 | 16 of 20 |
| Wrong node named | 0 of 20 | 4 of 20 |
| Inconclusive | 3 of 20 | 0 of 20 |
| Right node in the top three | 20 of 20 | 18 of 20 |
| **Eight held-out bugs** | | |
| Right node named | 12 of 16 | 11 of 16 |
| Wrong node named | 0 of 16 | 5 of 16 |
| Inconclusive | 4 of 16 | 0 of 16 |
| Right node in the top three | 15 of 16 | 12 of 16 |

- **It finds the right node about as often as Gemini alone.** A lead of one is too small to mean
  anything with so few bugs. The difference is in the misses: nodeproof said it could not tell,
  and Gemini named the wrong node.
- **What it missed:** a crash on an undelivered order (both times), a denied request sent to the
  refund step, a rejected approval treated as approved, an off-by-one in the refund window (once
  each), and a wrong status in the final reply (both times). In each case Gemini did not suggest a
  correction that worked, or said that the faulty node was fine.
- **What Gemini missed on its own:** mostly bugs where a later node shows the damage. It blamed
  the node that crashed, or the one that chose the amount.
- The first version named 14 of 20 on the ten demo bugs, fewer than Gemini. It was then improved
  using those bugs. The held-out bugs were written after the prompts were final. One fix came
  later, from trying the example in this README: a corrected run that still crashes no longer
  counts as fixed. It did not change the held-out score.
- "Never wrong" holds only for these 36 diagnoses. It was wrong once on that example, before the
  fix.
- Gemini often listed fewer than three nodes, which lowers its top-three score.

```bash
uv run python -m evals.diagnose_eval
```

### Which bugs can it write a test for?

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

### How accurate is the judge?

Measured on 26 demo runs (10 failing, 16 correct), each judged twice:

| | With a description of the agent | Without |
|---|---|---|
| Missed failures | 2 of 20 | 7 of 20 |
| False positives | 0 of 32 | 2 of 32 |

The description was written with the bugs in mind. The two misses with a description are the same
bug: a manager approved a smaller refund, and the agent paid the full amount.

```bash
uv run python -m evals.judge_eval --reasons
```

## Privacy and safety

- **Redaction happens before anything is saved.** API keys, tokens, emails, phone numbers, card
  numbers, and fields with names such as `password` or `full_name` are replaced. This is best
  effort. A name in free text is only caught if it also appears in one of those fields. Check a
  recording before you share it.
- **`judge`, `diagnose`, and suggested checks send the redacted trace to Google.** nodeproof asks Google not to store the request.
  On the free tier, Google may still use it to improve its products.
- **Trace text is treated as untrusted.** It can contain text from your customers or from web pages.
  It reaches Gemini only as marked data, tests only as escaped literals, and pull requests only as
  inline code. A model that reads hostile text can still be misled, which is why experiments and
  you decide, not the model.
- **`pr` scans again for secrets** and stops if it finds any.
- **Replay blocks network access and starting programs, but it is not a sandbox.** It does not
  stop your node code from writing to files or a local database.

## Limitations

- Async nodes, streaming model calls, `Send`, and several interrupts at the same time are not
  supported. nodeproof stops with an error when it meets one.
- Nodes that use the current time or random values may not replay. Capture tells you.
- A subgraph is recorded and corrected as a single node. Parallel nodes are corrected one at a
  time.
- Diagnosis finds a single node. If two nodes must both be fixed, it is inconclusive.
- If a node runs several times, only its last run is corrected and tested.
- A bug inside a tool, or in the graph's wiring between nodes that make no choice, is not found.
- Graph state must be something LangGraph can save in a checkpoint.
- A generated test covers one node, started from its saved state. It cannot check what later
  nodes do.
- Tools and models are answered from the recording, so a generated test cannot catch a bug inside
  a tool.
- Generated tests import `nodeproof.testing`, so your project needs nodeproof as a development
  dependency.
- Tests for a prompt bug call the real model. They carry the `live` marker and are skipped unless
  `NODEPROOF_LIVE` is set.
- Tested on Linux and Windows with Python 3.11 to 3.13, but not on macOS.

## Similar tools

Based on each project's own documentation in December 2026:

| Tool | What it does | How nodeproof differs |
|---|---|---|
| [LangSmith Engine](https://docs.langchain.com/langsmith/engine) | Finds recurring problems across production traces, diagnoses them, and opens pull requests that propose fixes | Runs locally on one failure, and proposes a test, never a fix |
| [Runtape](https://github.com/RehanMohammed985/runtape) | Reruns a decision to find which part of the *context* caused it, measures candidate fixes, and writes a test | Looks for the faulty *node* in a graph, and tests your node code |
| [Stepfork](https://github.com/utsab345/stepfork) | Records, replays, and compares runs, forks a trace at a step, and exports pytest tests, with or without LangGraph | Chooses the step by experiment, and checks each test against a fix |
| [TraceGuard AI](https://saurabh-oss.github.io/traceguard-ai/) | Turns monitoring alerts into pull requests that patch the code | Never changes application code |

These tools do more than nodeproof in many ways. Runtape and Stepfork do not need LangGraph and
are on PyPI. There are several projects named Traceguard, and this is the one that matched best.

## Contributing

Bug reports, ideas, and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
