# nodeproof: PLAN

On approval, this file is saved to the repo as `PLAN.md` and committed locally. Then Phase 1 starts, and work stops at the end of Phase 1.

## Questions (approving the plan accepts the defaults)

| # | Question | Default |
|---|---|---|
| Q1 | May generated tests import a small `nodeproof.testing` helper? This makes nodeproof a dev dependency of the target repo. | **Yes.** Strict replay is too much code to paste into every test. Until nodeproof is on PyPI, the PR text gives a git install line. |
| Q2 | Will you have a `GEMINI_API_KEY` by Phase 3? It is not set in this shell now. Is it free or paid tier? | **Needed from Phase 3.** Phases 1-2 need no key. Without one I build and test the code offline, but report judge and diagnosis accuracy as "not measured". |
| Q3 | Which Gemini model is the default? | **`gemini-helium`**: stable, has a free tier, $1.50 / $7.50 per 1M input/output tokens. Changeable in config. |
| Q4 | Is it OK that users must expose an *uncompiled* `StateGraph` factory? | **Yes.** nodeproof has to wrap nodes and attach its own checkpointer. |
| Q5 | Where do commits go? | **Local branch `v1`**, not `main`. Nothing is pushed. |

## Assumptions

- Python 3.11+ (required by LangGraph 1.3). CI runs 3.11-3.13 on Linux, plus one Windows job.
- V1 supports synchronous graphs. Async nodes, streaming model calls and `Send` fan-out are detected and rejected with a clear message.
- "Gemini only" applies to nodeproof itself and the demo. A user's agent may call any model through LangChain's `BaseChatModel` or our wrapper, because we only record at that boundary.
- The existing MIT `LICENSE` and `.gitignore` stay. `.nodeproof/` is added to `.gitignore`, and `uv.lock` is committed.

## Context

A failed agent run is easy to see in a trace, but hard to turn into a test that keeps it fixed. The node that shows the error is often not the node that caused it. nodeproof finds the cause by experiment (fork, correct one node, continue), then writes a pytest test and checks that it fails for the right reason.

**This space is not empty.** Checked today, to be rechecked in Phase 7:

- **Stepfork 0.3** records and replays, forks traces at a step, exports pytest tests, and has a LangGraph adapter. It is the closest overlap.
- **Runtape 0.5** finds which part of the *context* caused a decision, using reruns, and writes a test.
- **LangSmith Engine** diagnoses production traces, and opens PRs containing *fixes*.
- **"Traceguard"** is at least three unrelated projects. The likely match is TraceGuard AI (saurabh-oss), which opens patch PRs. **Please confirm which one you meant.**

nodeproof's distinct claim is narrower: node-level cause testing with controls, a verified red/green test, and a PR that states how strong its evidence is.

## Architecture

```
user graph factory
   |  wrap nodes, tools, models
capture --> .nodeproof/runs/<id>/  (redacted trace.json + checkpoints.sqlite)
   |
mark / judge --> confirmed FailureLabel + deterministic Expectation
   |
diagnose --> rank (rules + Gemini) --> fork + control --> Diagnosis
   |
generate --> test_*.py + fixture.json --> verify --> Verification
   |
pr --> secret scan --> dry run | confirmed gh PR
```

```
src/nodeproof/
  cli.py  config.py  models.py
  capture/   instrument.py  recorder.py  redact.py  store.py
  replay/    engine.py  matcher.py  guards.py
  llm/       base.py  gemini.py  budget.py  prompts.py
  signals/   exceptions.py  labels.py  judge.py
  diagnose/  rank.py  fork.py  verdict.py
  generate/  expectation.py  render.py  verify.py
  pr/        body.py  scan.py  github.py
  testing.py       # the only module generated tests import
  demo/            # refund agent, fake tools, scripted model, opaque cases
evals/             # answer key and scoring; not shipped in the package
tests/
```

### Pinned versions (latest on PyPI today)

`langgraph 1.3.6`, `langgraph-checkpoint 4.4.2`, `langgraph-checkpoint-sqlite 3.2.0`, `langchain-core 1.9.6`, `google-genai 3.12.0`, `pydantic 2.14.4`, `typer 0.29.5`, `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`.

`uv.lock` pins exact versions for development. The published package uses tested ranges (for example `langgraph>=1.3.6,<1.4`), because exact pins would conflict with users' own projects.

### Key decisions

1. **Wrap nodes before compile.** Replace each `StateGraph.nodes[name].runnable` with a wrapper. The same wrapper records I/O and, during a fork, returns a corrected output instead of running the node. `update_state` is the documented way to fork, but it is awkward with parallel nodes. The wrapper leaves routing, reducers and sibling nodes to LangGraph. The `nodes` attribute is not a documented extension point, so a contract test covers it and it is the first thing built in Phase 2.
2. **Checkpoints are redacted before they reach disk.** `SqliteSaver` would write raw state while the graph runs, and redacting mid-run could change behaviour. So the live run uses the in-memory saver, and a redacted copy is then written to SQLite. Cost: a hard process kill loses that trace.
3. **Redaction uses stable placeholders** (the same email always becomes the same fake email), so equality and matching still work. After capture, nodeproof replays once and reports if redaction changed the outcome.
4. **Strict matching.** A call matches on node, tool or model name, normalised arguments and occurrence number. No match raises `UnrecordedCallError`. The attempted call is logged first, so a test can still assert on its arguments.
5. **Corrected runs will make calls nobody recorded.** This is the hardest part of Phases 4-5: fixing a node changes what later nodes ask for. Options, all explicit: stop at the assertion point, supply a stub (labelled human-written), use `--allow-tool NAME`, or use `--live-model` within the call budget. Otherwise the result is "inconclusive".
6. **Network guard in replay.** Blocks outbound connects and DNS lookups. It does not block socket creation, which would break asyncio on Windows. It is a safety net, not a sandbox.
7. **Gemini uses the Interactions API** with JSON-schema output. Google now calls `generateContent` legacy. We always send `store=False`, because interactions are stored by default. The docs also say free-tier data is used to improve Google's products; the README and first live run will say so.
8. **Expectations are data, not code.** Gemini fills in a typed `Expectation`; our template renders it. Model or trace text never becomes Python source except as an escaped literal.

## Data models (Pydantic, versioned)

- **RunTrace**: schema version, run id, code commit and dirty flag, package versions, graph entrypoint, input, `NodeExecution[]`, `BoundaryCall[]`, final state, `ErrorInfo`, redaction summary.
- **NodeExecution**: node, step, checkpoint id before, namespace, parallel siblings, input, output, route taken, error.
- **BoundaryCall**: kind (model or tool), name, arguments, match key, occurrence, response or error, origin (recorded, human stub, live).
- **FailureLabel**: source (exception, human, judge), what should have happened, evidence quotes, `confirmed_by_human`.
- **Expectation**: one of tool called / not called, tool arguments, route, state value, no exception; plus target node or end of run.
- **Suspect**: node, rank, rule scores, Gemini reason. **Correction**: node, proposed output, source.
- **ForkResult**: correction or control, runs, passes, model calls used, status (fixed, not fixed, inconclusive).
- **Diagnosis**: verdict node or inconclusive, all corrections that worked, controls, budget used.
- **Verification**: red result and its reason, green result, evidence type (`fixed_code` or `corrected_output`), run counts.

## Phases

After each phase: run tests, ruff and mypy; show real output; commit locally; stop. The handover says how it works, which commands to run, what you should see, and what to check.

**1. Demo agent.** Seven nodes, fake tools, `interrupt()` for approval.
- Bugs are small exact-match edits applied to one correct agent, written to a temporary folder as normal-looking source. A drifted edit fails loudly.
- Cases have opaque ids (`c01`-`c10`). All nodes share one file, so paths reveal nothing.
- The answer key lives only in `evals/`. Specific bugs are not listed here either, since this file is in the repo. Mix: 2 crashes, 2 routing, 2 tool arguments, 1 lost state, 2 prompt, 1 delayed error, with at least 3 surfacing several nodes later.
- Offline runs use a scripted model that reacts to the prompt text. **This simulates prompt bugs; it does not show that real Gemini makes the same mistakes.**
- Tests: 10 fail as expected, 10 fixed versions pass, and the key cannot be reached from package code.

**2. Capture and replay.** Recorder, redaction, SQLite copy, strict replay, guards, `capture`. Tests: 10 outcomes match offline; tripwires on real tools and network never fire; planted secrets never appear in any written file, including the SQLite bytes.

**3. Failure signals.** `mark` (note required) and `judge`. Evidence quotes must exist word for word in the trace or the verdict is rejected. Measured on 10 failing and at least 10 good runs, reporting false positives and misses as counts. Default tests use recorded Gemini replies; the measurement itself needs the key.

**4. Test generation.** `generate` and `verify`.
- Red check: must fail in the call phase on the intended assertion or exception. Import, collection, setup and `UnrecordedCallError` failures do not count.
- Green check: fixed code if available, otherwise corrected output, labelled weaker.
- `corrected_output` replaces the guilty node, so it shows the assertion can pass, not that the node is fixed. The PR says this.
- No fix yet: `xfail(strict=True, raises=...)`.
- Prompt bugs: `live` marker, repeated runs, Wilson 95% interval, no "proves" wording.

**Phase 4 result:** the default model is now `gemini-3.5-flash-lite`. Eight offline bugs verify with fixed code. One of two prompt bugs verifies live; the other does not happen with the real model and is reported as unsupported. Results are in `evals/results/`.

**5. Diagnosis.**
- Rules: exception site, first unexpected route, missing or changed state keys, distance upstream of the failure, suspicious tool arguments.
- Gemini proposes what each suspect *should* have output given only its input, and may say "already correct". This limits corrections that simply write in the final answer. Corrections must fit the state schema.
- Each fork has an uncorrected control. If the control also passes, the result is inconclusive.
- Choose the earliest reliable fix, and report all that worked.
- Parallel nodes are corrected one at a time. A subgraph is treated as one node; its inner nodes are rejected clearly in V1, because the default subgraph has no parent-level checkpoint between them.
- `--max-calls` is a hard stop, checked before each call.
- Report top-1 and top-3 against the ask-Gemini baseline, listing every miss.

**Phase 5 result:** right node named in 17 of 20 diagnoses of the demo bugs and 12 of 16 of the held-out bugs, never a wrong one. Asking Gemini directly: 16 of 20 and 11 of 16. The README lists every miss.

**Model change (December 2026):** nodeproof now uses OpenAI (`gpt-6-luna`, Responses API) instead of Gemini, with the same prompts. Everything above and below about Gemini describes the original plan. All results were measured again: right node named in 16 of 20 and 14 of 16 diagnoses, a wrong one in 2 of 20 and 0 of 16. Asking the model directly: 20 of 20 and 15 of 16. The README explains the misses.

**Choosing between corrections (December 2026):** the earliest fix is no longer always chosen. If the model's first answer also works and is a different node, both are named. Neither rule alone was right every time across two models. Eight held-out bugs were added to test this. The README has the results.

**"Cannot tell" (December 2026):** corrections of a tool call and of state are now applied together, a useless route no longer spoils a correction, and there are two retries. On unseen bugs that alone changed nothing. The opt-in `--show-code` did: 21 inconclusive diagnoses became 8 with `gpt-6-luna`, with 4 wrong ones on ambiguous bugs.

**6. Pull request.** Dry run by default; real PR only after confirmation. File allowlist: test, fixture, evidence. `gh` and `git` run with argument lists, never a shell, and the body goes through a file. Trace text is escaped, length-limited, and has mentions and links disabled. Tested with malicious traces against fake `gh`.

**7. Release.** README, `nodeproof demo`, CONTRIBUTING, CI, built wheel installed in a clean environment. Not published.

## Main risks

| Risk | Response |
|---|---|
| Corrected runs diverge from recordings | Decision 5; count and report inconclusive cases |
| A later node masks the real cause | Earliest reliable fix, controls, report all successes |
| Gemini's proposed correction is wrong | Schema check, repeats, report as inconclusive rather than guess |
| Only 10 cases, written by the same author as the rules | Show counts, not just percentages; fix the rules before the final scored run; say this in the README |
| Answer key leaks | Import test, file-open audit during diagnosis, scan of every prompt for case text |
| Redaction misses something | Pattern plus field-name rules, user-defined rules, second scan before PR; described as best effort |
| Redaction changes behaviour | Post-capture replay check |
| LangGraph internals change | Contract tests, version ceiling |
| Untrusted checkpoint files | Strict msgpack mode, no pickle fallback |
| Replaying user code has side effects outside wrapped tools | Network guard, clear docs that it is not a sandbox |
| Gemini free-tier limits or model changes | Budget, recorded replies, model id stored with every result |

## Verification

Every phase ends with these, run in parallel where independent:

```
uv run pytest            # offline, no key; "live" tests excluded
uv run ruff check . ; uv run ruff format --check .
uv run mypy src
```

Offline tests run with `GEMINI_API_KEY` unset and the network guard on. The final end-to-end check is `nodeproof demo`: capture, mark, diagnose, generate, verify, then a dry-run PR, all offline using recorded Gemini replies, clearly labelled as recorded.

**Phase 3 result:** `gemini-helium` allows 20 requests a day on the free tier, too few for the judge measurement (104). It was measured on `gemini-3.5-flash-lite` instead; results are in `evals/results/`. The deterministic `Expectation` moves to Phase 4, where it is first used and confirmed.

**Phase 2 result:** wrapping `StateGraph.nodes` and `StateGraph.branches` works on LangGraph 1.3.6. Tested: same results as an unwrapped graph, and forking from a copied SQLite checkpoint with one node overridden, for ordinary, parallel, subgraph and `Command` nodes. `verify RUN_ID` replays a saved run; Phase 4 extends it to generated tests.
