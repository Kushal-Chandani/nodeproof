"""Replay must stop, loudly, instead of doing anything real."""

from __future__ import annotations

import _socket
import asyncio
import operator
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Send, interrupt

import nodeproof
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import RunStore
from nodeproof.errors import (
    BlockedSideEffectError,
    NodeproofError,
    UnrecordedCallError,
    UnsupportedGraphError,
)
from nodeproof.models import RunTrace
from nodeproof.replay.engine import ReplayResult, replay_run
from nodeproof.replay.guards import block_side_effects


class State(TypedDict, total=False):
    items: Annotated[list[Any], operator.add]
    messages: Annotated[list[AnyMessage], add_messages]


def one_node(function: Callable[..., Any]) -> Callable[[], Any]:
    def factory() -> Any:
        graph = StateGraph(State)
        graph.add_node("work", function)
        graph.add_edge(START, "work")
        graph.add_edge("work", END)
        return graph

    return factory


def capture(factory: Callable[[], Any], tmp_path: Path, **kwargs: Any) -> RunTrace:
    kwargs.setdefault("input", {"items": []})
    store = RunStore(tmp_path)
    trace = capture_run(factory, entrypoint="x:y", store=store, root=tmp_path, **kwargs)
    return store.load(trace.run_id)


def replay(trace: RunTrace, factory: Callable[[], Any], **kwargs: Any) -> ReplayResult:
    return replay_run(trace, factory, **kwargs)


def test_unrecorded_call_is_reported_even_if_the_agent_swallows_it(tmp_path: Path) -> None:
    asked = ["first"]
    real_calls: list[str] = []

    @nodeproof.record_tool
    def search(text: str) -> str:
        real_calls.append(text)
        return text.upper()

    def work(state: State) -> State:
        try:
            return {"items": [search(asked[0])]}
        except Exception:
            return {"items": ["gave up"]}

    trace = capture(one_node(work), tmp_path)
    assert trace.replay_problems == []
    asked[0] = "second"
    with pytest.raises(UnrecordedCallError, match=r"'search' called from node 'work'.*second"):
        replay(trace, one_node(work))
    assert real_calls == ["first"]


def test_one_extra_repeat_of_a_recorded_call_stops_replay(tmp_path: Path) -> None:
    times = [2]
    counter = iter(range(100))

    @nodeproof.record_tool
    def tick() -> int:
        return next(counter)

    def work(state: State) -> State:
        return {"items": [tick() for _ in range(times[0])]}

    trace = capture(one_node(work), tmp_path)
    assert replay(trace, one_node(work)).record.final_state["items"] == [0, 1]
    times[0] = 3
    with pytest.raises(UnrecordedCallError):
        replay(trace, one_node(work))


@pytest.mark.parametrize(
    "effect",
    [
        lambda: _socket.socket().connect(("192.0.2.1", 80)),
        lambda: _socket.getaddrinfo("example.invalid", 80),
        lambda: subprocess.run([sys.executable, "-c", ""], check=False),
    ],
    ids=["connect", "dns", "program"],
)
def test_unwrapped_side_effects_are_blocked(effect: Callable[[], Any], tmp_path: Path) -> None:
    live = [False]

    def work(state: State) -> State:
        if live[0]:
            try:
                effect()
            except Exception:
                return {"items": ["swallowed"]}
        return {"items": []}

    trace = capture(one_node(work), tmp_path)
    live[0] = True
    with pytest.raises(BlockedSideEffectError, match="record_tool"):
        replay(trace, one_node(work))


def test_guard_is_off_outside_replay_and_allows_asyncio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()  # drop the test suite's own network block, which would hide the guard

    async def nothing() -> int:
        return 1

    with block_side_effects() as guard:
        assert asyncio.run(nothing()) == 1
    assert guard.violation is None
    done = subprocess.run([sys.executable, "-c", ""], check=False)
    assert done.returncode == 0


def test_recorded_exceptions_come_back_with_their_type(tmp_path: Path) -> None:
    broken = [True]

    @tool
    def flaky(order: str) -> str:
        """Fail."""
        if broken[0]:
            raise TimeoutError("slow", order)
        return "fine"

    def work(state: State) -> State:
        try:
            return {"items": [flaky.invoke({"order": "A1"})]}
        except TimeoutError as error:
            return {"items": list(error.args)}

    trace = capture(one_node(work), tmp_path)
    broken[0] = False
    result = replay(trace, one_node(work))
    assert result.record.final_state["items"] == ["slow", "A1"]


class EchoModel(BaseChatModel):
    """Overrides generate(), which must not let it escape interception."""

    @property
    def _llm_type(self) -> str:
        return "echo"

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return super().generate(*args, **kwargs)

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        message = AIMessage(
            f"echo {messages[-1].content}",
            tool_calls=[{"name": "find", "args": {"q": "x"}, "id": "call-1"}],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_messages_with_random_ids_and_tool_messages_match(tmp_path: Path) -> None:
    @tool
    def find(q: str) -> str:
        """Find."""
        return f"found {q}"

    def work(state: State) -> State:
        answer = EchoModel().invoke(state["messages"])
        result = find.invoke(answer.tool_calls[0])
        assert result.tool_call_id == "call-1"
        final = EchoModel().invoke([*state["messages"], answer, result])
        return {"messages": [answer, result, final]}

    trace = capture(one_node(work), tmp_path, input={"messages": [HumanMessage("hi")]})
    assert trace.replay_problems == []
    assert [c.kind for c in trace.record.calls if not c.nested] == ["model", "tool", "model"]


def test_parallel_nodes_subgraph_and_interrupt(tmp_path: Path) -> None:
    @nodeproof.record_tool
    def ask(name: str) -> str:
        return f"{name}!"

    def factory() -> Any:
        inner = StateGraph(State)
        inner.add_node("inside", lambda s: {"items": [ask("same")]})
        inner.add_edge(START, "inside")
        graph = StateGraph(State)
        graph.add_node("left", lambda s: {"items": [ask("same")]})
        graph.add_node("right", lambda s: {"items": [ask("same")]})
        graph.add_node("sub", inner.compile())
        graph.add_node("human", lambda s: {"items": [interrupt("name?")]})
        graph.add_edge(START, "left")
        graph.add_edge(START, "right")
        graph.add_edge(["left", "right"], "sub")
        graph.add_edge("sub", "human")
        return graph

    trace = capture(factory, tmp_path, resumes=["Ada"])
    assert trace.replay_problems == []
    assert {c.node for c in trace.record.calls} == {"left", "right", "sub"}
    assert [e.status for e in trace.record.executions if e.node == "human"] == ["interrupted", "ok"]
    paused = capture(factory, tmp_path)
    assert paused.record.status == "paused"
    assert paused.replay_problems == []


async def _async_node(state: State) -> State:
    return {}


def _stream(state: State) -> State:
    list(EchoModel().stream("hi"))
    return {}


def _send_factory() -> Any:
    graph = StateGraph(State)
    graph.add_node("work", lambda s: {"items": []})
    graph.add_conditional_edges(START, lambda s: [Send("work", {})], ["work"])
    return graph


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (one_node(_async_node), "async"),
        (one_node(_stream), "BaseChatModel.stream"),
        (_send_factory, "Send"),
        (lambda: one_node(lambda s: {})().compile(), "leave out .compile()"),
    ],
    ids=["async", "stream", "send", "compiled"],
)
def test_unsupported_graphs_are_refused(
    factory: Callable[[], Any], message: str, tmp_path: Path
) -> None:
    with pytest.raises(
        UnsupportedGraphError, match=message.replace("(", r"\(").replace(")", r"\)")
    ):
        capture(factory, tmp_path)
    assert not list(tmp_path.rglob("trace.json"))


def test_unused_resume_values_are_an_error(tmp_path: Path) -> None:
    with pytest.raises(NodeproofError, match="were not used"):
        capture(one_node(lambda s: {}), tmp_path, resumes=["extra"])


def test_nondeterministic_code_is_reported_at_capture(tmp_path: Path) -> None:
    counter = iter(range(100))
    trace = capture(one_node(lambda s: {"items": [next(counter)]}), tmp_path)
    assert trace.replay_problems
    assert "final state differs from the recording" in trace.replay_problems
