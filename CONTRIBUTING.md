# Contributing to nodeproof

Thank you for helping. This guide covers how to report a problem, set up the project, and get a
change merged.

## Ways to help

- **Report a bug.** An agent that nodeproof cannot capture or replay is especially useful.
- **Suggest a feature.** Open an issue before writing a large change, so we can agree on the
  approach first. [PLAN.md](PLAN.md) covers what is planned.
- **Improve the docs or fix a small bug.** Go straight to a pull request.

## Reporting a bug

[Open an issue](https://github.com/Kushal-Chandani/nodeproof/issues) with:

- what you ran, what you expected, and the full error message
- your operating system and Python version
- the output of `nodeproof --version` and `uv pip show langgraph langchain-core`
- the smallest graph that shows the problem, if you can

> [!CAUTION]
> Do not attach a recording from `.nodeproof/` without reading it first. Redaction is best
> effort, and a trace can still hold private data.

**Security problems:** please do not post the details, or any leaked secret, in a public issue.
Open an issue that says only that you have a security report, and ask for a private way to
send it.

## Setting up

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and git. Fork the repository on
GitHub, then:

```bash
git clone https://github.com/YOUR-USERNAME/nodeproof.git
cd nodeproof
uv sync
uv run pytest
```

The tests run offline and need no API key.

## Making a change

1. Create a branch from `main`, for example `fix-interrupt-replay`.
2. Make the change, and add a test that fails without it.
3. Run all the checks:

   ```bash
   uv run pytest -n auto
   uv run ruff check .
   uv run ruff format .
   uv run mypy
   ```

4. Update the README if you changed what users see.
5. Open a pull request against `main`.

CI runs the same checks on Linux with Python 3.11 to 3.13, and on Windows.

### What makes a pull request easy to merge

- It does one thing, and the description says why it is needed.
- New behaviour has a test. A bug fix has a test that failed before the fix.
- It does not weaken an assertion or skip a test to get a pass. If something cannot work, say so.
- New dependencies are explained.

## Code layout

| Path | Contents |
|---|---|
| `src/nodeproof/boundary.py` | Intercepts model and tool calls |
| `src/nodeproof/session.py` | Runs a wrapped graph, for both capture and replay |
| `src/nodeproof/serialize.py` | Turns agent values into JSON and back |
| `src/nodeproof/capture/` | Wrapping nodes, redaction, and saving runs |
| `src/nodeproof/replay/` | Matching calls to the recording, and blocking side effects |
| `src/nodeproof/signals/` | Exceptions, human labels, and the judge |
| `src/nodeproof/diagnose/` | Ranking suspects, corrections, forks, and the verdict |
| `src/nodeproof/generate/` | Checks, writing the test, and verifying it |
| `src/nodeproof/pr/` | Evidence, pull request text, the secret scan, and git |
| `src/nodeproof/testing.py` | What generated tests import |
| `src/nodeproof/llm/` | The model interface and the OpenAI client |
| `src/nodeproof/demo/` | The refund agent and its planted bugs |
| `evals/` | The answer key and accuracy measurements, not part of the package |
| `tests/` | Offline tests |

## Rules that protect the results

nodeproof is only useful if its claims hold up. Tests enforce many of these rules.

- **Keep the answer key separate.** `evals/answer_key.json` says which node is at fault in each
  demo case. Only code in `evals/` and `tests/` may read it. Code outside `demo/` must not import
  the demo, apart from `cli.py`. Do not hint at a bug in file, variable, or case names.
- **Never go live without permission.** Replay must stop at a call that was not recorded.
- **Redact before writing.** No raw agent data may reach the disk, even for a moment.
- **Treat trace content as untrusted.** It must not act as instructions to a model, become Python
  code, or reach a shell.
- **A model's opinion is only a suggestion.** It never decides whether something passes.
- **Do not tune on the held-out bugs.** `evals/heldout.json` shows how well diagnosis does on bugs
  it was not adjusted for. If you change the method because of them, add new ones.
- **Report results as measured,** including failures, and say which model produced them.

## Adding a demo case

1. Add `src/nodeproof/demo/cases/cNN.json` with a scenario, the expected outcome, and the text
   edits that introduce the bug. Each edit must match the correct agent exactly once.
2. Add the matching entry to `evals/answer_key.json`.
3. Update the expected counts in `tests/test_demo_cases.py`, `tests/test_cli.py`, and
   `tests/test_judge_eval.py`, and add a check to `evals/generate_eval.py`.
4. Measure again, as described below.

## Tests that use OpenAI

Default tests never call OpenAI. Accuracy is computed from replies saved in
`evals/recordings/`. If you change a prompt, the trace format it sees, or the demo agent,
those replies may no longer apply, and the test tells you so. To collect new ones, set
`OPENAI_API_KEY` and run:

```bash
uv run python -m evals.judge_eval --live       # 104 requests
uv run python -m evals.generate_eval --live    # about 50 requests
uv run python -m evals.diagnose_eval --live    # about 300 requests, add --model for another model
uv run python -m evals.demo_replies            # copies the replies that `nodeproof demo` uses
```

The judge and diagnosis evaluations save replies as they arrive, so if you reach a rate limit,
run it again later to continue. Commit the updated recordings and results together, and mention
any change in accuracy in the pull request. If you have no key, say so and a maintainer can run
it.

## License

By contributing, you agree that your work is released under the [MIT License](LICENSE).
