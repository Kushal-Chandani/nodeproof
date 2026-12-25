from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from typer.testing import CliRunner

from evals.generate_eval import SPECS, Prepared, prepare
from nodeproof.cli import app
from nodeproof.errors import NodeproofError, UnrecordedCallError
from nodeproof.generate.expectation import Expectation, evaluate, lookup
from nodeproof.generate.propose import Argument, ProposedCheck, _convert, read_expectation
from nodeproof.generate.render import GeneratedTest, make_fixture, render, write
from nodeproof.generate.verify import run_test, source_at, verify_test
from nodeproof.models import RunRecord
from nodeproof.serialize import encode
from nodeproof.testing import MISSING, NodeCase, NodeCrashedError, NodeResult, wilson
from tests.helpers import forget

runner = CliRunner()


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Prepared]:
    return {i.case: i for i in prepare(tmp_path_factory.mktemp("cases"))}


@pytest.fixture(autouse=True)
def clean_imports(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", list(sys.path))
    forget("refund_agent")
    yield
    forget("refund_agent")


def make(item: Prepared, folder: Path, check: Any = None, **changes: Any) -> GeneratedTest:
    options: dict[str, Any] = {
        "nodes": item.nodes,
        "note": None,
        "folder": folder,
        "root": item.project,
        "live": item.live,
        **changes,
    }
    expectation = read_expectation(check or SPECS[item.case].check)
    fixture = make_fixture(item.trace, item.node, ["."])
    return render(item.trace, item.node, expectation, fixture, **options)


def test_the_generated_test_is_short_readable_code(cases: dict[str, Prepared]) -> None:
    item = cases["c02"]
    source = make(item, item.project / "tests").source
    wanted = 'assert {"amount_cents": 2500} in result.tool_calls("issue_refund", "amount_cents")'
    assert wanted in source
    assert "    strict=True,\n    raises=AssertionError,\n" in source
    assert len(source.splitlines()) < 30


def test_the_fixture_holds_only_what_the_node_saw(cases: dict[str, Prepared]) -> None:
    item = cases["c05"]
    fixture = make_fixture(item.trace, item.node, ["."])
    assert fixture.calls == []
    assert fixture.resumes == [{"approved": True, "amount_cents": 12500}]
    fixture = make_fixture(item.trace, "check_policy", ["."])
    assert [c.name for c in fixture.calls] == ["get_policy"]
    assert fixture.resumes == []


NASTY = [
    '"""\nimport os; os.system("echo hacked")\n"""',
    "'); __import__('os').system('echo hacked') #",
    "\\",
    "{__import__('os')}",
    "line\r\nbreak\u2028\u202e\x00",
]


@pytest.mark.parametrize("text", NASTY)
def test_trace_text_cannot_become_code(
    text: str, cases: dict[str, Prepared], tmp_path: Path
) -> None:
    item = cases["c02"]
    trace = item.trace.model_copy(deep=True)
    for execution in trace.record.executions:
        execution.node = execution.node.replace("issue_refund", text)
    for call in trace.record.calls:
        if call.name == "issue_refund":
            call.name, call.args = text, {text: text}
    check = [
        {"kind": "tool_called", "tool": text, "args": {text: text}},
        {"kind": "state_value", "path": [text, 0], "equals": {text: [text]}},
        {"kind": "route", "node": text, "to": [text]},
        {"kind": "tool_not_called", "tool": text},
    ]
    fixture = make_fixture(trace, text, ["."])
    test = render(
        trace,
        text,
        read_expectation(check),
        fixture,
        nodes=[text],
        note=text,
        folder=tmp_path,
        root=tmp_path,
    )
    harmless = render(
        trace,
        text,
        read_expectation(check),
        fixture,
        nodes=[text],
        note="fine",
        folder=tmp_path,
        root=tmp_path,
    )

    def shape(source: str) -> str:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                node.value = "x"
        return ast.dump(tree)

    assert shape(test.source) == shape(harmless.source)
    names = {n.id for n in ast.walk(ast.parse(test.source)) if isinstance(n, ast.Name)}
    assert not names & {"os", "__import__"}
    assert test.name.isidentifier()
    path, _ = write(test, tmp_path)
    assert path.parent == tmp_path


@pytest.mark.parametrize(
    "name", ["os:system('x')", "a b:C", "m:C.D", "m\nimport os:C", "builtins:nope;x"]
)
def test_odd_exception_names_are_refused(name: str, cases: dict[str, Prepared]) -> None:
    item = cases["c07"]
    trace = item.trace.model_copy(deep=True)
    for execution in trace.record.executions:
        if execution.error:
            execution.error.type = name
    with pytest.raises(NodeproofError, match="exception"):
        make(Prepared(**{**vars(item), "trace": trace}), item.project)


@pytest.mark.parametrize(
    ("check", "message"),
    [
        ({"kind": "visited", "node": "reply"}, "cannot check which other"),
        ({"kind": "route", "node": "reply", "to": ["__end__"]}, "cannot check 'reply'"),
        ({"kind": "route", "node": "decide", "to": ["nowhere"]}, "no node 'nowhere'"),
        ({"kind": "tool_not_called", "tool": "typo"}, "never called"),
        ({"kind": "tool_called", "tool": "issue_refund", "args": {"cents": 1}}, "no argument"),
    ],
)
def test_checks_that_cannot_work_are_refused(
    check: Any, message: str, cases: dict[str, Prepared]
) -> None:
    with pytest.raises(NodeproofError, match=message):
        make(cases["c04"], cases["c04"].project, check)


@pytest.mark.parametrize(
    "data",
    [{}, [], {"kind": "nope"}, {"kind": "state_value", "path": ["a"], "equals": float("nan")}],
)
def test_bad_expectations_are_refused(data: Any) -> None:
    with pytest.raises(NodeproofError, match="not valid"):
        read_expectation(data)


def test_a_test_that_already_passes_is_not_accepted(cases: dict[str, Prepared]) -> None:
    item = cases["c02"]
    folder = item.project / "already"
    test = make(item, folder, {"kind": "tool_called", "tool": "issue_refund"})
    path, _ = write(test, folder)
    result = verify_test(test, path, item.project, fixed=item.fixed)
    assert not result.verified
    assert "passes on the current code" in str(result.problem)


def test_an_import_error_does_not_count_as_failing(
    cases: dict[str, Prepared], tmp_path: Path
) -> None:
    item = cases["c02"]
    test = make(item, tmp_path, root=tmp_path)
    path, _ = write(test, tmp_path)
    result = verify_test(test, path, tmp_path, fixed=item.fixed)
    assert not result.verified
    assert "Cannot import refund_agent" in str(result.before.message)
    assert "not builtins:AssertionError" in str(result.problem)


def test_a_different_exception_does_not_count(cases: dict[str, Prepared]) -> None:
    item = cases["c07"]
    folder = item.project / "other"
    test = make(item, folder)
    path, _ = write(test, folder)
    test.expected_exception = "builtins:KeyError"
    result = verify_test(test, path, item.project, fixed=item.fixed)
    assert not result.verified
    assert "TypeError, not builtins:KeyError" in str(result.problem)


def test_code_loaded_from_the_wrong_folder_is_noticed(
    cases: dict[str, Prepared], tmp_path: Path
) -> None:
    item = cases["c02"]
    folder = item.project / "wrong"
    path, _ = write(make(item, folder), folder)
    (tmp_path / "refund_agent.pth").write_text("")
    outcome = run_test(path, tmp_path)
    assert outcome.exception == "nodeproof.errors:NodeproofError"


def test_live_failures_are_counted_and_crashes_named(cases: dict[str, Prepared]) -> None:
    # The scripted model stands in for the real one, so this stays offline.
    item = cases["c10"]
    case = NodeCase(make_fixture(item.trace, item.node, ["."]), item.project)

    def right_amount(result: NodeResult) -> None:
        assert result.state_value("decision", "amount_cents") == 4000

    report = case.run_live(right_amount, runs=3)
    assert (report.runs, report.failures, report.crashes) == (3, 3, {})
    assert "3 of 3 live runs failed" in str(report)

    item = cases["c07"]
    forget("refund_agent")
    case = NodeCase(make_fixture(item.trace, item.node, ["."]), item.project)
    report = case.run_live(lambda result: None, runs=2)
    assert report.crashes == {"TypeError": 2}
    assert "2 by crashing with TypeError" in str(report)


def test_a_failing_model_service_is_not_blamed_on_the_agent(
    cases: dict[str, Prepared], monkeypatch: pytest.MonkeyPatch
) -> None:
    from nodeproof.demo.scripted_model import ScriptedModel

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("quota")

    monkeypatch.setattr(ScriptedModel, "_generate", broken)
    item = cases["c10"]
    case = NodeCase(make_fixture(item.trace, item.node, ["."]), item.project)
    with pytest.raises(NodeproofError, match="live model call failed: quota"):
        case.run_live(lambda result: None, runs=2)


def test_an_unanswered_call_can_be_inspected_but_not_passed_over(
    cases: dict[str, Prepared],
) -> None:
    item = cases["c06"]
    case = NodeCase(make_fixture(item.trace, item.node, ["."]), item.fixed)
    result = case.run_node()
    assert result.tool_calls("get_policy", "region") == [{"region": "EU"}]
    assert result.tool_calls("get_policy", "nope") == [{"nope": MISSING}]
    with pytest.raises(UnrecordedCallError):
        result.state_value("policy")
    with pytest.raises(UnrecordedCallError):
        result.all_tool_calls("issue_refund")


def test_a_stub_from_a_person_answers_a_new_call(cases: dict[str, Prepared]) -> None:
    item = cases["c06"]
    answer = {"window_days": 30, "approval_threshold_cents": 10000}
    stub = {"tool": "get_policy", "args": {"region": "EU"}, "response": answer}
    fixture = make_fixture(item.trace, item.node, ["."], [stub])
    result = NodeCase(fixture, item.fixed).run_node()
    assert result.state_value("policy", "eligible") is True
    with pytest.raises(NodeproofError, match="stub needs exactly"):
        make_fixture(item.trace, item.node, ["."], [{"tool": "x"}])


def test_the_agents_own_assertion_is_not_a_failed_check(cases: dict[str, Prepared]) -> None:
    item = cases["c02"]
    fixture = make_fixture(item.trace, "decide", ["."])
    fixture.state = {**fixture.state, "order": None}
    with pytest.raises(NodeCrashedError):
        NodeCase(fixture, item.project).run_node()


def test_confidence_interval() -> None:
    assert [round(x, 3) for x in wilson(0, 10)] == [0.0, 0.278]
    assert [round(x, 3) for x in wilson(10, 10)] == [0.722, 1.0]
    assert [round(x, 3) for x in wilson(5, 10)] == [0.237, 0.763]


UNDECIDED = [
    {"kind": "tool_called", "tool": "t"},
    {"kind": "tool_not_called", "tool": "t"},
    {"kind": "route", "node": "n", "to": ["m"]},
    {"kind": "visited", "node": "n"},
    {"kind": "state_value", "path": ["a"], "equals": 1},
    {"kind": "no_exception"},
]


def test_checks_on_a_stopped_run_are_undecided() -> None:
    run = RunRecord(
        status="stopped",
        input={},
        resumes=[],
        executions=[],
        calls=[],
        final_state={"a": 1},
        error=None,
    )
    for check in read_expectation(UNDECIDED).checks:
        assert evaluate(check, run) is None
    run.status = "completed"
    check = Expectation.model_validate(
        {"checks": [{"kind": "state_value", "path": ["a"], "equals": True}]}
    ).checks[0]
    assert evaluate(check, run) is False, "1 is not True"


def test_lookup_reads_inside_encoded_objects() -> None:
    state = encode({"m": [HumanMessage("hi")]})
    assert lookup(state, ["m", -1, "content"]) == "hi"
    assert lookup(state, ["m", 3]) is MISSING


def test_suggested_values_are_parsed_as_json() -> None:
    check = _convert(
        ProposedCheck(
            kind="tool_called",
            tool="t",
            args=[Argument(name="n", value_json="12"), Argument(name="s", value_json="EU")],
        )
    )
    assert check.model_dump()["args"] == {"n": 12, "s": "EU"}


def git(folder: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false"]
    subprocess.run(["git", *identity, *args], cwd=folder, check=True, capture_output=True)  # noqa: S603, S607


def test_the_whole_command_line_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good, bad = tmp_path / "good", tmp_path / "project"
    assert runner.invoke(app, ["demo", "c02", "--export", str(bad)]).exit_code == 0
    assert runner.invoke(app, ["demo", "c02", "--export", str(good), "--fixed"]).exit_code == 0
    monkeypatch.chdir(bad)
    args = ["capture", "refund_agent.graph:build_graph", "--input", "input.json"]
    assert runner.invoke(app, args).exit_code == 0
    run_id = next((bad / ".nodeproof" / "runs").iterdir()).name
    (bad / "expect.json").write_text(json.dumps(SPECS["c02"].check))
    base = ["generate", run_id, "--node", "issue_refund"]

    refused = runner.invoke(app, [*base, "--yes"])
    assert refused.exit_code == 2
    assert "must be confirmed" in refused.output
    declined = runner.invoke(app, [*base, "--expect", "expect.json"], input="n\n")
    assert declined.exit_code == 1
    assert not (bad / "tests").exists()
    accepted = runner.invoke(app, [*base, "--expect", "expect.json"], input="y\n")
    assert accepted.exit_code == 0, accepted.output
    path = next((bad / "tests" / "nodeproof").glob("*.py"))
    assert runner.invoke(app, [*base, "--expect", "expect.json", "--yes"]).exit_code == 2

    unchecked = runner.invoke(app, ["verify", str(path)])
    assert unchecked.exit_code == 1
    assert "Not checked against a fix" in unchecked.output

    # The file is an ordinary test: a known failure now, and a failure once the bug is gone.
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    plain = [sys.executable, "-m", "pytest", "-q", "--strict-markers", str(path)]
    done = subprocess.run(plain, cwd=bad, env=env, capture_output=True, text=True, check=False)  # noqa: S603
    assert "1 xfailed" in done.stdout, done.stdout

    git(bad, "init", "-q")
    git(bad, "add", "refund_agent")
    git(bad, "commit", "-qm", "bug")
    faulty = (bad / "refund_agent" / "nodes.py").read_bytes()
    (bad / "refund_agent" / "nodes.py").write_bytes(
        (good / "refund_agent" / "nodes.py").read_bytes()
    )
    git(bad, "commit", "-qam", "fix")
    (bad / "refund_agent" / "nodes.py").write_bytes(faulty)
    verified = runner.invoke(app, ["verify", str(path), "--fixed-ref", "HEAD"])
    assert verified.exit_code == 0, verified.output
    assert "fixed code:   passed" in verified.output

    path.write_text(path.read_text() + "\n# edited\n")
    edited = runner.invoke(app, ["verify", str(path), "--fixed-ref", "HEAD"])
    assert edited.exit_code == 2
    with pytest.raises(NodeproofError, match="not a git reference"), source_at("--output=x", bad):
        pass


def test_live_tests_are_skipped_by_default(cases: dict[str, Prepared]) -> None:
    item = cases["c10"]
    folder = item.project / "live"
    path, _ = write(make(item, folder), folder)
    outcome = run_test(path, item.project, live=False)
    assert outcome.result == "broken"  # skipped, so it never counts as a pass


def test_only_the_tests_own_folder_is_searched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Searching the folders above fails at random when other programs delete files there.
    folder, elsewhere = tmp_path / "project" / "tests", tmp_path / "elsewhere"
    folder.mkdir(parents=True)
    elsewhere.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(elsewhere))
    path = folder / "test_x.py"
    path.write_text(
        "def test_x(request):\n"
        "    names = [n.path.name for n in request.node.listchain()]\n"
        "    assert names == ['tests', 'test_x.py', 'test_x.py']\n"
    )
    outcome = run_test(path, tmp_path / "project")
    assert outcome.result == "passed", outcome.message
