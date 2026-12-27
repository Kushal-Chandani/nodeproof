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
`issue_refund`, but the experiments show that an earlier node caused it:

```text
=== 2. diagnose: correct one node at a time, and see what fixes the run
  ...
  lookup_order: fixed
      came out right: 3 of 3 with the correction, 0 of 3 without
  issue_refund: inconclusive
  ...
  Asked directly, with no experiments, the model blamed: lookup_order
  Node at fault, by experiment: lookup_order
```

Here the model also names the right node without experiments. That is not always so, as the
[results](#results) show. The demo then prints the test, the result of checking it, and the pull
request it would propose. Its tools and agent model are fakes, and the replies of the model that
diagnoses it, `gpt-6-luna`, were recorded earlier.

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

You can also ask the model for an opinion with `nodeproof judge RUN_ID`. Its verdict stays a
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

This needs an [OpenAI API key](#configuration). Without `--expect`, the model suggests the checks
and you confirm them. A corrected run can need answers that were never recorded. nodeproof then stops
and tells you what to allow: `--allow-tool NAME` really runs that tool, and `--live-model` lets
your agent call its real models. `--max-calls` is a hard limit on model calls.

If the diagnosis cannot tell, try `--show-code`. It also sends OpenAI the source of the suspected
nodes, so that the model knows which names and values your code uses.

If you already know which node is at fault, skip this step and use `--node` in the next one.

**7. Write the test.**

```bash
uv run nodeproof generate 20261225-101500-3fa9c1 --node advise
```

Without `--node`, the test is for the node that the diagnosis named. In this example the two nodes
disagree about the name of a field, so changing either one fixes the run, and the diagnosis may
name both. Here we decide that `advise` should be the one to change.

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
| `nodeproof diagnose RUN_ID [--expect FILE] [--allow-tool NAME]... [--live-model] [--show-code] [--max-calls N]` | Find the node at fault by experiment |
| `nodeproof generate RUN_ID [--node NAME] [--expect FILE] [--live]` | Write a test, after you confirm what it checks |
| `nodeproof verify TEST_FILE [--fixed-ref REF \| --fixed-path DIR]` | Check that a test fails now and passes once fixed |
| `nodeproof mark RUN_ID --note TEXT` | Label a run as a failure, and say what should have happened |
| `nodeproof mark RUN_ID --ok` | Label a run as correct |
| `nodeproof judge RUN_ID` | Ask the model whether the run went wrong |
| `nodeproof pr RUN_ID [--create]` | Show the pull request, or open it after you confirm |
| `nodeproof demo` | Run the whole pipeline on a bundled agent, offline |
| `nodeproof demo CASE [--fixed] [--export DIR]` | Run one demo bug, or write its source to a folder |

Add `--help` to any command for its options. Recordings are saved in `.nodeproof/runs/`.
Add `.nodeproof/` to your `.gitignore`.

## Configuration

Everything in `nodeproof.toml` is optional. Put it in the folder you run nodeproof from.

```toml
graph = "my_agent:build_graph"        # so you can leave it out of `capture`
model = "gpt-6-luna"                  # this is the default
paths = ["."]                         # folders to import the graph from, such as "src"
description = """
What the agent is supposed to do. The judge and the diagnosis work better with this.
"""

[redact]
fields = ["loyalty_id"]               # extra field names to redact
patterns = ['EMP-\d+']                # extra regular expressions to redact
```

`judge` and `diagnose` need an [OpenAI API key](https://platform.openai.com/api-keys), and so does
any command that has to suggest checks. Set `OPENAI_API_KEY` in your environment, or copy
[.env.example](.env.example) to `.env` in the same folder and fill it in. `model` can be any OpenAI
model that supports structured outputs. This key is only for nodeproof. Your agent can use any
model.

> [!NOTE]
> OpenAI bills for each request. A diagnosis of the demo agent took about 6 requests and cost less
> than one US cent with the default model, at the
> [prices](https://developers.openai.com/api/docs/models/gpt-6-luna) of December 2026. Larger
> traces cost more, and so do your agent's own model calls with `--live-model`.

## How it works

```mermaid
flowchart LR
    agent["Your graph"] --> capture
    capture -->|redacted| run[("Saved run and<br/>checkpoints")]
    run --> label["mark / judge"]
    label --> diagnose
    subgraph diagnose["diagnose"]
        direction TB
        rank["Rank suspects:<br/>rules and the model"] --> fork["Continue from the checkpoint before<br/>a node, with and without a correction"]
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
- **Diagnosis** tests up to five suspects. For each, the model sees what that node knew and what
  simple rules noticed about it, but not what the right outcome was. It says what the node should
  have done, or that it did its job. nodeproof then continues the run from the checkpoint before
  the node, with the correction and without. If a later step crashes, or the correction does not
  fit, the model gets up to two more tries, and is told only what went wrong. If the run also comes out right without it, the
  experiment proves nothing and is reported as inconclusive. When a real model is involved, each
  side runs three times. If several corrections work every time, there are two clues to the right
  one. A later node can hide a mistake, so the earliest is likely. The model's own first answer,
  given before any experiment, is a second opinion. If they agree, that node is named. If not,
  both are, and you choose with `generate --node`.
- **A generated test** runs one real node from its saved state. Calls are answered from the
  fixture. Text from a trace only ever enters the test as an escaped literal, never as code.
- **The judge** must quote the trace exactly. If any quote is not in the trace, its verdict is
  rejected.

## Results

Everything here was measured in December 2026 with OpenAI's `gpt-6-luna` on one small demo agent,
by the same person who wrote the bugs. Expect worse results on real agents. The model's replies
are saved in the repository, so you can recompute the results without an API key, apart from the
live prompt tests. The prompts were written while using a Gemini model, and were not changed for
this one.

### Finding the node at fault

There are 42 bugs: the ten demo bugs, and 32 more that were written in four rounds to test changes
to the method. Each was diagnosed twice. The baseline is the same model's own first answer, given
the same trace, description, and expected outcome, but no experiments and no code.

| All 84 diagnoses | Right node | Two named, one right | Only a wrong node | Cannot tell |
|---|---|---|---|---|
| **`gpt-6-luna`, the default** | 60 | 3 | 0 | 21 |
| with `--show-code` | 70 | 2 | 4 | 8 |
| just asking the model | 80 | - | 4 | - |
| **`gpt-5.4-nano`, a weaker model** | 42 | 3 | 2 | 37 |
| with `--show-code` | 47 | 2 | 10 | 25 |
| just asking the model | 54 | - | 30 | - |

The last round of eight bugs was written after every change was final, so it is the fairest test,
and the hardest:

| Last round, 16 diagnoses | Right node | Two named, one right | Only a wrong node | Cannot tell |
|---|---|---|---|---|
| **`gpt-6-luna`** | 7 | 1 | 0 | 8 |
| with `--show-code` | 8 | 0 | 4 | 4 |
| just asking the model | 13 | - | 3 | - |
| **`gpt-5.4-nano`** | 5 | 1 | 1 | 9 |
| with `--show-code` | 5 | 0 | 6 | 5 |
| just asking the model | 8 | - | 8 | - |

- **The experiments do not find the right node more often than just asking.** They are stricter: a
  node is named only if a correction for it was run and worked, with a control. That gives you
  evidence and a test, and fewer wrong answers from a weaker model.
- **"Cannot tell" mostly means that the model blamed the right node, but could not say exactly what
  it should have written.** Without the code it has to guess names, such as `order_not_found`.
  `--show-code` fixes many of these.
- **`--show-code` also gives more wrong answers.** With `gpt-6-luna`, all four are two bugs in which
  one node saves a value under a name that the next node does not read. Changing either node fixes
  that. The answer key names the first, and the model chose the second. With `gpt-5.4-nano` there
  are other wrong answers too, so use it with a good model.
- **What stays unsolved:** a node that crashed before it called a tool, because a correction cannot
  add the call. Also a node whose mistake the model does not see.
- **Naming two nodes came from these results.** Always naming the earliest node whose correction
  worked was wrong twice with `gpt-6-luna`. Trusting the model's first answer instead was wrong
  once with `gpt-5.4-nano`.
- An earlier measurement with `gemini-3.5-flash-lite`, on the first 18 bugs, named the right node
  29 of 36 times and never a wrong one. Asking that model directly was right 27 of 36 times. The
  [old results](https://github.com/Kushal-Chandani/nodeproof/tree/a511a77/evals/results) are in
  the git history.

```bash
uv run python -m evals.diagnose_eval
uv run python -m evals.diagnose_eval --model gpt-5.4-nano --code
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
- When the model suggested the checks for the eight offline bugs, 6 of 8 were right. The other two
  were rejected when verified. This is why a person has to confirm them. The instructions for
  suggesting checks were improved once using these same bugs, so expect less on yours.

### How accurate is the judge?

Measured on 26 demo runs (10 failing, 16 correct), each judged twice:

| | With a description of the agent | Without |
|---|---|---|
| Missed failures | 1 of 20 | 4 of 20 |
| False positives | 4 of 32 | 3 of 32 |

The description was written with the bugs in mind. The one miss with a description is a reply that
was rejected because its quote was not in the trace. All the false positives come from the same two
runs: a question the agent could not answer, and a refund request without an order number. The
judge said the agent should have replied differently.

```bash
uv run python -m evals.judge_eval --reasons
```

## Privacy and safety

- **Redaction happens before anything is saved.** API keys, tokens, emails, phone numbers, card
  numbers, and fields with names such as `password` or `full_name` are replaced. This is best
  effort. A name in free text is only caught if it also appears in one of those fields. Check a
  recording before you share it.
- **`judge`, `diagnose`, and suggested checks send the redacted trace to OpenAI.** nodeproof asks
  OpenAI not to store the response. OpenAI may still
  [keep it for up to 30 days](https://developers.openai.com/api/docs/guides/your-data) to check for
  abuse. It says it does not train on API data unless you opt in.
- **Your source code is sent only if you use `diagnose --show-code`.** It sends the functions of up
  to five suspected nodes, redacted in the same way.
- **Trace text is treated as untrusted.** It can contain text from your customers or from web pages.
  It reaches the model only as marked data, tests only as escaped literals, and pull requests only as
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
- A correction can fix the run for the wrong reason, so a wrong node can still be named. Read the
  correction before you trust the verdict.
- If two nodes disagree, for example about the name of a field, either one can be named.
- A node that crashed before it called a tool is often inconclusive.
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
