"""The whole pipeline on one demo bug, offline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import typer

from nodeproof import show
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.redact import Redactor
from nodeproof.capture.store import DIAGNOSIS, GENERATED, VERIFICATION, RunStore
from nodeproof.demo.cases import Outcome, load_build_graph, load_case, policy, write_agent
from nodeproof.demo.recorded_model import RecordedModel
from nodeproof.demo.scripted_model import ScriptedModel
from nodeproof.diagnose.fork import Lab
from nodeproof.diagnose.rank import steps_of
from nodeproof.diagnose.verdict import Diagnosis, diagnose
from nodeproof.errors import NodeproofError
from nodeproof.generate.derive import checks_from
from nodeproof.generate.expectation import Expectation, describe
from nodeproof.generate.propose import read_expectation
from nodeproof.generate.render import SavedTest, graph_nodes, make_fixture, render, write
from nodeproof.generate.verify import verify_test
from nodeproof.llm.base import CallBudget, ModelClient
from nodeproof.pr.body import body, title
from nodeproof.pr.evidence import collect
from nodeproof.pr.scan import stop_if_secrets

CASE = "c03"
FAKE_TOOLS = frozenset({"get_order", "get_policy", "issue_refund", "send_reply"})


def expected_checks(outcome: Outcome) -> Expectation:
    """The right outcome of a demo run as checks. They never say which node is at fault."""
    checks: list[dict[str, object]] = [
        {"kind": "state_value", "path": ["resolution"], "equals": outcome.resolution}
    ]
    checks += [
        {"kind": "tool_called", "tool": "issue_refund", "args": r.model_dump()}
        for r in outcome.refunds
    ] or [{"kind": "tool_not_called", "tool": "issue_refund"}]
    if outcome.approvals_requested:
        checks.append({"kind": "visited", "node": "approval"})
    return read_expectation(checks)


def tour(client: ModelClient | None = None) -> Diagnosis:
    typer.echo("A refund agent with a planted bug. Its tools and its model are fakes, and the")
    typer.echo("diagnosing model's answers were recorded earlier, so this runs offline.")
    with tempfile.TemporaryDirectory(prefix="nodeproof-demo-", ignore_cleanup_errors=True) as name:
        return _tour(Path(name), client)


def _tour(folder: Path, client: ModelClient | None) -> Diagnosis:
    case = load_case(CASE)
    root, fixed = folder / "project", folder / "fixed"
    build = load_build_graph(write_agent(root, case.edits))
    write_agent(fixed, [])
    store = RunStore(root)

    def factory() -> object:
        return build(ScriptedModel())

    _heading("1. capture: record the failing run")
    typer.echo(f"  message:  {case.scenario.input['message']}")
    trace = capture_run(
        factory,
        case.scenario.input,
        entrypoint="refund_agent.graph:build_graph",
        store=store,
        root=root,
    )
    show.record(trace.record)

    _heading("2. diagnose: correct one node at a time, and see what fixes the run")
    expectation = expected_checks(case.scenario.expected)
    typer.echo("  A person confirmed that the run should have met these checks:")
    for check in expectation.checks:
        typer.echo(f"  - {describe(check)}")
    budget = CallBudget(100)
    lab = Lab(
        trace=trace,
        factory=factory,
        root=root,
        store=store,
        expectation=expectation,
        budget=budget,
        allow_tools=FAKE_TOOLS,
        live_models=True,
    )
    result = diagnose(
        lab, client or RecordedModel(budget), description=policy(), progress=show.suspect
    )
    store.write_note(trace.run_id, DIAGNOSIS, result)
    typer.echo(
        f"  Asked directly, with no experiments, the model blamed: {result.model_ranking[0]}"
    )
    typer.echo(f"  Node at fault, by experiment: {' or '.join(result.nodes) or 'inconclusive'}")
    if len(result.nodes) != 1:
        raise NodeproofError("The demo did not find the node at fault")

    _heading("3. generate: write a test for that node")
    node = result.nodes[0]
    correction = result.correction_for(node)
    assert correction is not None
    checks = checks_from(correction, next(s for s in steps_of(trace) if s.node == node))
    assert checks is not None
    tests = root / "tests" / "nodeproof"
    test = render(
        trace,
        node,
        checks,
        make_fixture(trace, node, ["."]),
        nodes=graph_nodes(factory),
        note=None,
        folder=tests,
        root=root,
    )
    path, _ = write(test, tests)
    store.write_note(
        trace.run_id, GENERATED, SavedTest(test=test, expectation=checks, correction=correction)
    )
    typer.echo("  You would confirm what it checks before it is saved.\n")
    typer.echo("".join(f"    {line}\n" for line in test.source.splitlines()))

    _heading("4. verify: it must fail now, for the right reason, and pass once fixed")
    verification = verify_test(test, path, root, fixed=fixed, fixed_source="the corrected agent")
    store.write_note(trace.run_id, VERIFICATION, verification)
    show.verification(verification)
    if not verification.verified:
        raise NodeproofError("The demo test was not verified")

    _heading("5. pr: the pull request it would propose (nothing is sent)")
    package = collect(store, trace.run_id, root, tests)
    text = body(package)
    stop_if_secrets(
        {**package.files, "text": text}, root, lambda env: Redactor(env=env), [trace.run_id]
    )
    typer.echo(f"Title: {title(package)}\nFiles: {', '.join(package.files)}\n\n{text}")
    return result


def _heading(text: str) -> None:
    typer.echo(f"\n=== {text}")
