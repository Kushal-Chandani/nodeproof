"""Diagnosis on small graphs, with a fake model whose corrections are scripted."""

from __future__ import annotations

import json
import operator
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typer.testing import CliRunner

from nodeproof import record_model, record_tool
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import RunStore
from nodeproof.cli import app
from nodeproof.diagnose.fork import Lab
from nodeproof.diagnose.rank import Step, steps_of
from nodeproof.diagnose.verdict import Diagnosis, diagnose, possible_routes
from nodeproof.errors import NodeproofError
from nodeproof.generate.derive import checks_from
from nodeproof.generate.propose import read_expectation
from nodeproof.llm.base import CallBudget, ModelError, ModelReply
from nodeproof.models import Correction
from tests.helpers import forget

Answer = dict[str, Any]
CORRECT: Answer = {
    "reason": "fine",
    "already_correct": True,
    "output": [],
    "route": [],
    "tool_args": [],
}


def fix(**output: Any) -> Answer:
    fields = [{"name": k, "value_json": json.dumps(v)} for k, v in output.items()]
    return {**CORRECT, "already_correct": False, "output": fields}


class FakeModel:
    """Suspects every node it is told to, and gives scripted corrections."""

    model = "fake"

    def __init__(
        self, order: list[str], answers: dict[str, Answer | list[Answer]], budget: CallBudget
    ) -> None:
        self.order, self.answers, self.budget = order, answers, budget
        self.prompts: list[str] = []

    def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
        self.budget.spend()
        self.prompts.append(prompt)
        if "suspects" in schema["properties"]:
            suspects = [{"node": n, "why": "maybe"} for n in self.order]
            return ModelReply(json.dumps({"reason": "", "suspects": suspects}))
        step = prompt.split("<step>\n")[1].split("\n</step>")[0]
        answer = self.answers.get(json.loads(step)["node"], CORRECT)
        if isinstance(answer, list):
            answer = answer.pop(0)
        return ModelReply(json.dumps(answer))


def run_diagnosis(
    tmp_path: Path,
    factory: Callable[[], Any],
    expect: Any,
    order: list[str],
    answers: dict[str, Any],
    *,
    input: Any = None,
    resumes: list[Any] | None = None,
    max_calls: int = 50,
    **options: Any,
) -> tuple[Diagnosis, FakeModel]:
    store = RunStore(tmp_path)
    trace = capture_run(
        factory, input or {}, resumes=resumes, entrypoint="x:y", store=store, root=tmp_path
    )
    assert trace.replay_problems == []
    before = {p.name: p.read_bytes() for p in store.folder(trace.run_id).iterdir()}
    budget = CallBudget(max_calls)
    model = FakeModel(order, answers, budget)
    lab = Lab(
        trace=trace,
        factory=factory,
        root=tmp_path,
        store=store,
        expectation=read_expectation(expect),
        budget=budget,
        **options,
    )
    result = diagnose(lab, model)
    after = {p.name: p.read_bytes() for p in store.folder(trace.run_id).iterdir()}
    assert before == after, "experiments must not change the saved run"
    return result, model


class State(TypedDict, total=False):
    a: int
    b: int
    c: int


def chain() -> Any:
    """a is wrong (should be 1), and b and c pass the mistake on."""
    graph = StateGraph(State)
    graph.add_node("one", lambda s: {"a": 5})
    graph.add_node("two", lambda s: {"b": s["a"] * 10})
    graph.add_node("three", lambda s: {"c": s["b"] + 1})
    graph.add_edge(START, "one")
    graph.add_edge("one", "two")
    graph.add_edge("two", "three")
    graph.add_edge("three", END)
    return graph


WANT_11 = {"kind": "state_value", "path": ["c"], "equals": 11}


def status(result: Diagnosis) -> dict[str, str]:
    return {s.node: s.status for s in result.suspects}


def test_the_earliest_node_that_fixes_the_run_wins(tmp_path: Path) -> None:
    # "two" can hide the mistake. "three" is suspected most, but did its job.
    answers = {"one": fix(a=1), "two": fix(b=10)}
    result, _ = run_diagnosis(tmp_path, chain, WANT_11, ["three", "two", "one"], answers)
    assert result.nodes == ["one"]
    assert status(result) == {"one": "fixed", "two": "fixed", "three": "already_correct"}
    assert result.ranking == ["one", "two", "three"]
    assert result.warnings == []
    for suspect in result.suspects[:2]:
        assert suspect.corrected
        assert suspect.control
        assert (suspect.corrected.passed, suspect.control.passed) == (1, 0)


def test_two_nodes_are_named_if_the_model_and_the_order_disagree(tmp_path: Path) -> None:
    answers = {"one": fix(a=1), "two": fix(b=10), "three": fix(c=11)}
    result, _ = run_diagnosis(tmp_path, chain, WANT_11, ["two", "three", "one"], answers)
    assert result.nodes == ["two", "one"]
    assert result.ranking == ["one", "two", "three"]
    assert len(result.warnings) == 1
    assert "suspected two first, but one ran earlier" in result.warnings[0]
    assert result.correction_for("one")
    assert result.correction_for("two")


def test_the_models_first_answer_needs_a_correction_that_works(tmp_path: Path) -> None:
    answers = {"one": fix(a=1), "two": fix(b=11), "three": fix(c=11)}
    result, _ = run_diagnosis(tmp_path, chain, WANT_11, ["two", "three", "one"], answers)
    assert status(result)["two"] == "not_fixed"
    assert result.nodes == ["one"]


def test_no_working_correction_is_inconclusive(tmp_path: Path) -> None:
    result, _ = run_diagnosis(tmp_path, chain, WANT_11, ["one"], {"one": fix(a=2)})
    assert result.nodes == []
    assert status(result)["one"] == "not_fixed"


def test_an_earlier_node_that_was_not_settled_is_reported(tmp_path: Path) -> None:
    answers = {"one": fix(c=11), "three": fix(c=11)}  # "one" does not write c
    result, _ = run_diagnosis(tmp_path, chain, WANT_11, ["one", "three"], answers)
    assert result.nodes == ["three"]
    assert status(result)["one"] == "inconclusive"
    assert any("could not be ruled out: one" in w for w in result.warnings)


def test_a_run_that_was_right_is_refused(tmp_path: Path) -> None:
    right = {"kind": "state_value", "path": ["c"], "equals": 51}
    with pytest.raises(NodeproofError, match="already does what is expected"):
        run_diagnosis(tmp_path, chain, right, ["one"], {})


def test_the_call_limit_is_hard(tmp_path: Path) -> None:
    answers = {"one": fix(a=1), "two": fix(b=10), "three": fix(c=11)}
    order = ["three", "two", "one"]
    result, model = run_diagnosis(tmp_path, chain, WANT_11, order, answers, max_calls=2)
    assert len(model.prompts) == 2
    assert result.model_calls == 2
    assert status(result) == {"three": "fixed", "two": "not_tested", "one": "not_tested"}
    assert "limit of 2" in result.warnings[0]
    assert "could not be ruled out: two, one" in result.warnings[1]


def test_a_bad_correction_gets_one_more_try(tmp_path: Path) -> None:
    result, model = run_diagnosis(tmp_path, chain, WANT_11, ["one"], {"one": [fix(c=11), fix(a=1)]})
    assert result.nodes == ["one"]
    assert "does not write 'c'" in model.prompts[2]


def test_a_later_crash_is_fed_back_without_the_expected_result(tmp_path: Path) -> None:
    answers = {"one": [fix(a="x"), fix(a=1)]}
    result, model = run_diagnosis(tmp_path, chain, WANT_11, ["one"], answers)
    assert result.nodes == ["one"]
    assert "A later step then failed: TypeError" in model.prompts[2]
    assert "11" not in model.prompts[2]


class Both(TypedDict, total=False):
    left: int
    right: int
    log: Annotated[list[str], operator.add]
    total: int


def parallel() -> Any:
    graph = StateGraph(Both)
    graph.add_node("left", lambda s: {"left": 1, "log": ["l"]})
    graph.add_node("right", lambda s: {"right": 100, "log": ["r"]})
    graph.add_node("join", lambda s: {"total": s["left"] + s["right"], "log": ["j"]})
    graph.add_edge(START, "left")
    graph.add_edge(START, "right")
    graph.add_edge(["left", "right"], "join")
    graph.add_edge("join", END)
    return graph


def test_parallel_nodes_are_corrected_one_at_a_time(tmp_path: Path) -> None:
    want = [
        {"kind": "state_value", "path": ["total"], "equals": 3},
        {"kind": "state_value", "path": ["log"], "equals": ["l", "r", "j"]},
    ]
    order = ["left", "right", "join"]
    result, _ = run_diagnosis(tmp_path, parallel, want, order, {"right": fix(right=2)})
    assert result.nodes == ["right"], "and its sibling and the reducer still worked"


def test_parallel_nodes_that_both_fix_it_are_a_tie(tmp_path: Path) -> None:
    want = {"kind": "state_value", "path": ["total"], "equals": 3}
    answers = {"left": fix(left=-97), "right": fix(right=2)}
    result, _ = run_diagnosis(tmp_path, parallel, want, ["left", "right"], answers)
    assert sorted(result.nodes) == ["left", "right"]
    assert any("parallel" in w for w in result.warnings)


def test_a_crash_is_blamed_on_the_node_that_crashed_not_on_its_neighbour(tmp_path: Path) -> None:
    neighbour_started = threading.Event()

    def left(state: Both) -> Both:
        if state["total"] < 0:
            neighbour_started.wait(5)
            raise ValueError("negative")
        return {"left": 1}

    def right(state: Both) -> Both:
        neighbour_started.set()
        return {"right": 1}

    def factory() -> Any:
        graph = StateGraph(Both)
        graph.add_node("begin", lambda s: {"total": 5})
        graph.add_node("left", left)
        graph.add_node("right", right)
        graph.add_edge(START, "begin")
        graph.add_edge("begin", "left")
        graph.add_edge("begin", "right")
        return graph

    want = {"kind": "state_value", "path": ["total"], "equals": 3}
    answers = {"begin": [fix(total=-1), fix(total=3)]}
    result, model = run_diagnosis(tmp_path, factory, want, ["begin"], answers)
    assert result.nodes == ["begin"]
    assert "ValueError: negative in 'left'" in model.prompts[2]


def test_all_crashes_of_parallel_nodes_are_reported_in_a_fixed_order(tmp_path: Path) -> None:
    def fail(name: str, delay: float) -> Callable[[Both], Both]:
        def node(state: Both) -> Both:
            if state["total"] < 0:
                time.sleep(delay)
                raise ValueError(name)
            return {}

        return node

    want = {"kind": "state_value", "path": ["total"], "equals": 3}
    for index, delays in enumerate([(0.0, 0.3), (0.3, 0.0)]):

        def factory(delays: tuple[float, float] = delays) -> Any:
            graph = StateGraph(Both)
            graph.add_node("begin", lambda s: {"total": 5})
            graph.add_node("left", fail("l", delays[0]))
            graph.add_node("right", fail("r", delays[1]))
            graph.add_edge(START, "begin")
            graph.add_edge("begin", "left")
            graph.add_edge("begin", "right")
            return graph

        answers = {"begin": [fix(total=-1), fix(total=3)]}
        _, model = run_diagnosis(tmp_path / str(index), factory, want, ["begin"], answers)
        assert "ValueError: l in 'left', and ValueError: r in 'right'" in model.prompts[2]


def with_subgraph() -> Any:
    outer = StateGraph(State)
    outer.add_node("start", lambda s: {"a": 1})
    outer.add_node("inner", chain().compile())
    outer.add_node("end", lambda s: {"c": s["c"] * 2})
    outer.add_edge(START, "start")
    outer.add_edge("start", "inner")
    outer.add_edge("inner", "end")
    outer.add_edge("end", END)
    return outer


def test_a_subgraph_is_tested_as_one_node(tmp_path: Path) -> None:
    want = {"kind": "state_value", "path": ["c"], "equals": 22}
    result, _ = run_diagnosis(tmp_path, with_subgraph, want, ["inner"], {"inner": fix(c=11)})
    assert result.nodes == ["inner"]
    assert "two" not in result.ranking


PAID: list[int] = []


@record_tool
def price(item: str) -> int:
    return {"tea": 3, "coffee": 5}[item]


@record_tool
def pay(amount: int) -> str:
    PAID.append(amount)
    return f"paid {amount}"


class Shop(TypedDict, total=False):
    item: str
    price: int
    receipt: str


def shop() -> Any:
    graph = StateGraph(Shop)
    graph.add_node("choose", lambda s: {"item": "coffee"})
    graph.add_node("look_up", lambda s: {"price": price(s["item"])})
    graph.add_node("checkout", lambda s: {"receipt": pay(s["price"])})
    graph.add_edge(START, "choose")
    graph.add_edge("choose", "look_up")
    graph.add_edge("look_up", "checkout")
    graph.add_edge("checkout", END)
    return graph


WANT_TEA = {"kind": "tool_called", "tool": "pay", "args": {"amount": 3}}


def test_real_tools_run_only_if_allowed(tmp_path: Path) -> None:
    PAID.clear()
    answers = {"choose": fix(item="tea")}
    result, _ = run_diagnosis(tmp_path / "1", shop, WANT_TEA, ["choose"], answers)
    assert result.nodes == []
    assert "--allow-tool price" in result.suspects[0].detail
    assert PAID == [5], "only the capture paid"

    allowed = frozenset({"price"})
    result, _ = run_diagnosis(
        tmp_path / "2", shop, WANT_TEA, ["choose"], answers, allow_tools=allowed
    )
    assert result.nodes == ["choose"]
    assert PAID == [5, 5], "the attempt to pay 3 was enough to decide, so nothing was paid"


def test_tool_arguments_can_be_corrected(tmp_path: Path) -> None:
    args = [{"name": "amount", "value_json": "3"}]
    answer = {**CORRECT, "already_correct": False, "tool_args": [{"tool": "pay", "args": args}]}
    result, _ = run_diagnosis(tmp_path, shop, WANT_TEA, ["checkout"], {"checkout": answer})
    assert result.nodes == ["checkout"]


def test_a_tool_call_and_a_state_field_can_be_corrected_together(tmp_path: Path) -> None:
    """Correcting only the call is not enough here, and only the field would skip the call."""

    def factory() -> Any:
        graph = StateGraph(Shop)
        graph.add_node("checkout", lambda s: {"receipt": pay(5), "item": "unpaid", "price": 7})
        graph.add_edge(START, "checkout")
        return graph

    want = [
        WANT_TEA,
        {"kind": "state_value", "path": ["item"], "equals": "paid"},
        {"kind": "state_value", "path": ["price"], "equals": 7},
    ]
    args = [{"name": "amount", "value_json": "3"}]
    answer = {**fix(item="paid"), "tool_args": [{"tool": "pay", "args": args}]}
    result, model = run_diagnosis(
        tmp_path, factory, want, ["checkout"], {"checkout": answer}, allow_tools=frozenset({"pay"})
    )
    assert result.nodes == ["checkout"]
    assert len(model.prompts) == 2, "both ways of applying it came from one answer"


def test_state_from_the_model_is_left_out_if_the_tool_call_was_enough(tmp_path: Path) -> None:
    args = [{"name": "amount", "value_json": "3"}]
    answer = {**fix(receipt="made up"), "tool_args": [{"tool": "pay", "args": args}]}
    result, _ = run_diagnosis(tmp_path, shop, WANT_TEA, ["checkout"], {"checkout": answer})
    correction = result.correction_for("checkout")
    assert correction
    assert correction.output is None


def test_a_route_is_ignored_for_a_node_that_makes_no_choice(tmp_path: Path) -> None:
    answers = {"one": {**fix(a=1), "route": ["somewhere"]}}
    result, model = run_diagnosis(tmp_path, chain, WANT_11, ["one"], answers)
    assert result.nodes == ["one"]
    assert len(model.prompts) == 4, "no retry was needed"


def test_a_third_answer_sees_both_earlier_ones(tmp_path: Path) -> None:
    answers = {"one": [fix(shape=1), fix(a="x"), fix(a=1)]}
    result, model = run_diagnosis(tmp_path, chain, WANT_11, ["one"], answers)
    assert result.nodes == ["one"]
    assert "If 'shape' belongs inside one of these" in model.prompts[2]
    assert "does not write 'shape'" in model.prompts[3]
    assert "A later step then failed: TypeError" in model.prompts[3]
    assert "11" not in model.prompts[3]


def test_code_is_sent_only_if_asked_for_and_is_redacted(tmp_path: Path) -> None:
    def one(state: State) -> State:
        owner = "someone@example.com"
        return {"a": len(owner)}

    def factory() -> Any:
        graph = StateGraph(State)
        graph.add_node("one", one)
        graph.add_edge(START, "one")
        return graph

    want = {"kind": "state_value", "path": ["a"], "equals": 1}
    _, model = run_diagnosis(tmp_path / "1", factory, want, ["one"], {"one": fix(a=1)})
    assert not any("def one" in p for p in model.prompts)
    result, model = run_diagnosis(
        tmp_path / "2", factory, want, ["one"], {"one": fix(a=1)}, show_code=True
    )
    assert result.showed_code
    assert "def one" not in model.prompts[0]
    assert "def one" in model.prompts[1]
    assert "someone@example.com" not in model.prompts[1]


def test_nodes_without_readable_source_are_still_tested(tmp_path: Path) -> None:
    want = {"kind": "state_value", "path": ["c"], "equals": 22}
    result, _ = run_diagnosis(
        tmp_path, with_subgraph, want, ["inner"], {"inner": fix(c=11)}, show_code=True
    )
    assert result.nodes == ["inner"]


def asks() -> Any:
    def ask(state: State) -> State:
        answer = interrupt("how many?")
        return {"a": answer["n"] + 1}

    def ask_again(state: State) -> State:
        return {"c": state["a"] + interrupt("more?")["n"]}

    graph = StateGraph(State)
    graph.add_node("ask", ask)
    graph.add_node("again", ask_again)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", "again")
    graph.add_edge("again", END)
    return graph


def test_a_corrected_node_does_not_use_up_later_answers(tmp_path: Path) -> None:
    result, _ = run_diagnosis(
        tmp_path, asks, WANT_11, ["ask"], {"ask": fix(a=1)}, resumes=[{"n": 1}, {"n": 10}]
    )
    assert result.nodes == ["ask"]


def routes() -> Any:
    def choose(state: State) -> Command[Any]:
        return Command(update={"a": 1}, goto="skip")

    graph = StateGraph(State)
    graph.add_node("choose", choose, destinations=("approve", "skip"))
    graph.add_node("approve", lambda s: {"b": interrupt("ok?")["n"]})
    graph.add_node("skip", lambda s: {"b": 0})
    graph.add_edge(START, "choose")
    graph.add_edge("approve", END)
    graph.add_edge("skip", END)
    return graph


def test_a_corrected_route_that_needs_a_person(tmp_path: Path) -> None:
    want = {"kind": "state_value", "path": ["b"], "equals": 7}
    answers = {"choose": {**CORRECT, "already_correct": False, "route": ["approve"]}}
    result, _ = run_diagnosis(tmp_path / "1", routes, want, ["choose"], answers)
    assert result.nodes == []
    assert "--resume" in result.suspects[0].detail
    result, _ = run_diagnosis(
        tmp_path / "2", routes, want, ["choose"], answers, extra_resumes=[{"n": 7}]
    )
    assert result.nodes == ["choose"]
    assert possible_routes(routes()) == {"choose": ["approve", "skip"]}


def with_model(answers: list[int]) -> Callable[[], Any]:
    @record_model
    def guess(a: int) -> int:
        return answers.pop(0)

    def build() -> Any:
        graph = StateGraph(State)
        graph.add_node("one", lambda s: {"a": 5})
        graph.add_node("two", lambda s: {"c": guess(s["a"])})
        graph.add_edge(START, "one")
        graph.add_edge("one", "two")
        graph.add_edge("two", END)
        return graph

    return build


@pytest.mark.parametrize(
    ("live", "expected", "runs", "passed"),
    [
        ([11, 11, 11, 50, 50, 50], "fixed", 3, 3),
        ([11, 9, 11, 50, 50, 50], "unreliable", 3, 2),
        ([9, 9, 9], "not_fixed", 3, 0),
    ],
)
def test_live_models_are_repeated(
    live: list[int], expected: str, runs: int, passed: int, tmp_path: Path
) -> None:
    factory = with_model([50, *live])
    result, _ = run_diagnosis(
        tmp_path, factory, WANT_11, ["one"], {"one": fix(a=1)}, live_models=True
    )
    suspect = result.suspects[0]
    assert (suspect.node, suspect.status) == ("one", expected)
    assert suspect.corrected
    assert (suspect.corrected.runs, suspect.corrected.passed) == (runs, passed)
    assert result.nodes == (["one"] if expected == "fixed" else [])


def test_a_failure_that_was_only_bad_luck_is_noticed(tmp_path: Path) -> None:
    # The correction seems to work, but the model also gets it right without one.
    factory = with_model([50, 11, 11, 11, 11, 50, 11])
    result, _ = run_diagnosis(
        tmp_path, factory, WANT_11, ["one"], {"one": fix(a=1)}, live_models=True
    )
    assert result.nodes == []
    assert "without a correction, 2 of 3 times" in result.suspects[0].detail


def test_live_model_calls_count_towards_the_limit(tmp_path: Path) -> None:
    factory = with_model([50, 11, 11, 11, 11])
    result, _ = run_diagnosis(
        tmp_path, factory, WANT_11, ["one"], {"one": fix(a=1)}, live_models=True, max_calls=3
    )
    assert result.model_calls == 3
    assert result.nodes == []


def test_a_run_that_comes_right_by_itself_proves_nothing(tmp_path: Path) -> None:
    # The mistake depends on something nodeproof does not control.
    seen: list[int] = []

    def flaky(state: State) -> State:
        seen.append(1)
        return {"c": 50 if len(seen) <= 2 else 11}  # wrong while recording and checking

    def build() -> Any:
        graph = StateGraph(State)
        graph.add_node("one", lambda s: {"a": 5})
        graph.add_node("two", flaky)
        graph.add_edge(START, "one")
        graph.add_edge("one", "two")
        graph.add_edge("two", END)
        return graph

    result, _ = run_diagnosis(tmp_path, build, WANT_11, ["one"], {"one": fix(a=1)})
    assert result.nodes == []
    assert "without a correction, 1 of 1" in result.suspects[0].detail


def test_reserved_names_in_a_correction_are_refused(tmp_path: Path) -> None:
    evil = fix(a={"$type": "exception", "class": "builtins:SystemExit", "value": []})
    result, _ = run_diagnosis(tmp_path, chain, WANT_11, ["one"], {"one": evil})
    assert status(result)["one"] == "inconclusive"
    assert "reserved names" in next(s.detail for s in result.suspects if s.node == "one")


def test_checks_are_derived_from_what_the_correction_changed(tmp_path: Path) -> None:
    trace = capture_run(shop, {}, entrypoint="x:y", store=RunStore(tmp_path), root=tmp_path)
    choose, look_up, checkout = steps_of(trace)

    def derived(step: Step, **changes: Any) -> Any:
        found = checks_from(Correction(node=step.node, source="model", **changes), step)
        return [c.model_dump() for c in found.checks] if found else None

    assert derived(checkout, tool_args={"pay": {"amount": 3}}) == [WANT_TEA]
    assert derived(look_up, output={"price": 3}) == [
        {"kind": "state_value", "path": ["price"], "equals": 3}
    ]
    assert derived(choose, output={"item": "coffee"}) is None, "nothing changed"
    assert derived(choose, output={"item": "a nice cup of tea"}) is None, "only wording"
    assert derived(choose, route=["checkout"]) == [
        {"kind": "route", "node": "choose", "to": ["checkout"]}
    ]


def test_the_command_line_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From a failed run to a verified test, with only the model faked."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    forget("refund_agent")
    runner = CliRunner()
    runner.invoke(app, ["demo", "c08", "--export", str(tmp_path)])
    args = ["capture", "refund_agent.graph:build_graph", "--input", "input.json"]
    assert runner.invoke(app, [*args, "--resume", "resume.json"]).exit_code == 0
    run_id = next((tmp_path / ".nodeproof" / "runs").iterdir()).name
    (tmp_path / "want.json").write_text('{"kind": "tool_not_called", "tool": "issue_refund"}')

    missing_key = runner.invoke(app, ["diagnose", run_id, "--expect", "want.json", "--yes"])
    assert missing_key.exit_code == 2
    assert "OPENAI_API_KEY" in missing_key.output
    assert runner.invoke(app, ["generate", run_id]).exit_code == 2, "there is no diagnosis yet"

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    answers = {"approval": {**CORRECT, "already_correct": False, "route": ["reply"]}}
    monkeypatch.setattr(
        "nodeproof.cli.OpenAIClient",
        lambda key, model, budget: FakeModel(["approval"], answers, budget),
    )
    base = ["diagnose", run_id, "--expect", "want.json", "--yes"]
    blocked = runner.invoke(app, base)
    assert blocked.exit_code == 1, blocked.output
    assert "--live-model" in blocked.output
    # The scripted model of the demo is the "real" model here.
    found = runner.invoke(app, [*base, "--live-model", "--allow-tool", "send_reply"])
    assert found.exit_code == 0, found.output
    assert "Node at fault: approval" in found.output
    assert "3 of 3 with the correction, 0 of 3 without" in found.output

    written = runner.invoke(app, ["generate", run_id], input="y\n")
    assert written.exit_code == 0, written.output
    assert "node approval routes to reply" in written.output
    path = next((tmp_path / "tests" / "nodeproof").glob("*.py"))
    checked = runner.invoke(app, ["verify", str(path)])
    assert checked.exit_code == 0, checked.output
    assert "weaker evidence" in checked.output
    forget("refund_agent")


def test_a_model_service_failure_is_not_a_result(tmp_path: Path) -> None:
    class OutOfQuota(FakeModel):
        def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
            if self.prompts:
                raise ModelError("usage limit reached")
            return super().generate(system, prompt, schema)

    store = RunStore(tmp_path)
    trace = capture_run(chain, {}, entrypoint="x:y", store=store, root=tmp_path)
    budget = CallBudget(9)
    lab = Lab(trace, chain, tmp_path, store, read_expectation(WANT_11), budget)
    with pytest.raises(ModelError, match="usage limit"):
        diagnose(lab, OutOfQuota(["one"], {}, budget))


def test_a_run_that_still_crashes_is_not_fixed(tmp_path: Path) -> None:
    def crash(state: State) -> State:
        return {"c": state["b"]}  # nobody writes b

    def build() -> Any:
        graph = StateGraph(State)
        graph.add_node("one", lambda s: {"a": 5})
        graph.add_node("two", crash)
        graph.add_edge(START, "one")
        graph.add_edge("one", "two")
        graph.add_edge("two", END)
        return graph

    # "one" writes the final answer in advance, which does not stop "two" from crashing.
    answers = {"one": fix(c=11), "two": fix(c=11)}
    result, _ = run_diagnosis(tmp_path, build, WANT_11, ["one", "two"], answers)
    assert result.nodes == ["two"]
    assert status(result)["one"] == "not_fixed"
