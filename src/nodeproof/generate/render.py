"""Writes the pytest file and its fixture.

Everything that comes from a trace, a person, or a model enters the test as a Python literal
made by ``repr``, or as a name checked against a strict pattern. It can never become code.
"""

from __future__ import annotations

import builtins
import json
import os
import re
from pathlib import Path
from typing import Any

from langgraph.graph import END
from pydantic import BaseModel

from nodeproof.errors import NodeproofError
from nodeproof.generate.expectation import (
    Check,
    Expectation,
    NoException,
    Route,
    StateValue,
    ToolCalled,
    ToolNotCalled,
    Visited,
    tool_arguments,
)
from nodeproof.models import BoundaryCall, Correction, NodeExecution, RunTrace
from nodeproof.session import GraphFactory
from nodeproof.testing import Fixture

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", re.ASCII)
LIVE_RUNS = 10


class GeneratedTest(BaseModel):
    name: str
    source: str
    fixture: Fixture
    expected_exception: str
    live: bool

    def fixture_text(self) -> str:
        return printable(self.fixture.model_dump_json(indent=2)) + "\n"


class SavedTest(BaseModel):
    """A generated test and how it came about, kept with the run."""

    test: GeneratedTest
    expectation: Expectation
    correction: Correction | None = None


def node_run(trace: RunTrace, node: str) -> list[NodeExecution]:
    """All attempts of the node's last task. Pausing for a person gives more than one."""
    runs = [e for e in trace.record.executions if e.node == node]
    if not runs:
        known = ", ".join(dict.fromkeys(e.node for e in trace.record.executions))
        raise NodeproofError(f"Node {node!r} did not run. These did: {known}")
    return [e for e in runs if e.task_id == runs[-1].task_id]


def make_fixture(
    trace: RunTrace, node: str, paths: list[str], stubs: list[dict[str, Any]] | None = None
) -> Fixture:
    """Keep only what the node saw: its state, its calls, and a person's answers to it."""
    attempts = node_run(trace, node)
    task = attempts[0].task_id
    before = 0
    for execution in trace.record.executions:
        if execution is attempts[0]:
            break
        before += execution.status == "interrupted"
    pauses = sum(e.status == "interrupted" for e in attempts)
    calls = [
        c.model_copy(update={"task_id": None}) for c in trace.record.calls if c.task_id == task
    ]
    for stub in stubs or []:
        if set(stub) != {"tool", "args", "response"}:
            raise NodeproofError('Each stub needs exactly "tool", "args", and "response"')
        calls.append(
            BoundaryCall(
                node=node,
                kind="tool",
                name=stub["tool"],
                args=stub["args"],
                response=stub["response"],
                origin="human",
            )
        )
    return Fixture(
        run_id=trace.run_id,
        entrypoint=trace.entrypoint,
        paths=paths,
        node=node,
        state=attempts[0].input,
        resumes=trace.record.resumes[before : before + pauses],
        calls=calls,
    )


def graph_nodes(factory: GraphFactory) -> list[str]:
    """The names a route may lead to."""
    return [*getattr(factory(), "nodes", {}), END]


def check_applies(expectation: Expectation, trace: RunTrace, node: str, nodes: list[str]) -> None:
    """Reject checks that this node could never meet, or that say nothing."""
    tools = {c.name for c in trace.record.calls if c.kind == "tool"}
    for check in expectation.checks:
        if isinstance(check, Visited):
            raise NodeproofError("A test of one node cannot check which other nodes run")
        if isinstance(check, Route) and check.node != node:
            raise NodeproofError(f"The test runs {node!r}, so it cannot check {check.node!r}")
        if isinstance(check, Route) and (unknown := set(check.to) - set(nodes)):
            raise NodeproofError(f"The graph has no node {sorted(unknown)[0]!r} to route to")
        if isinstance(check, ToolNotCalled) and check.tool not in tools:
            raise NodeproofError(f"The run never called a tool named {check.tool!r}")
        if isinstance(check, ToolCalled):
            known = [tool_arguments(c) for c in trace.record.calls if c.name == check.tool]
            extra = set(check.args) - {name for args in known for name in args}
            if known and extra:
                raise NodeproofError(f"Tool {check.tool!r} has no argument {sorted(extra)[0]!r}")


def render(
    trace: RunTrace,
    node: str,
    expectation: Expectation,
    fixture: Fixture,
    *,
    nodes: list[str],
    note: str | None,
    folder: Path,
    root: Path,
    live: bool = False,
) -> GeneratedTest:
    check_applies(expectation, trace, node, nodes)
    slug = re.sub(r"[^a-z0-9]+", "_", node.lower()).strip("_")[:40] or "node"
    name = f"test_{slug}_{trace.run_id[-6:]}"
    crashed = node_run(trace, node)[-1].error
    expected, exception_import = ("AssertionError", None)
    if crashed is not None and not live:
        expected, exception_import = _exception(crashed.type)
    relative = Path(os.path.relpath(root, folder)).as_posix()
    if Path(relative).is_absolute():
        raise NodeproofError("Save the test inside the project folder")

    lines = [
        f'"""Generated by nodeproof from run {trace.run_id}. Runs the real node code."""',
        "",
        *(["import os", ""] if live else []),
        "import pytest",
        "",
        *([exception_import] if exception_import else []),
        f"from nodeproof.testing import {'NodeResult, ' if live else ''}load_case",
        "",
        f"CASE = load_case(__file__, root={literal(relative)})",
        f"NODE = {literal(node)}",
    ]
    if note:
        lines.append(f"SHOULD_HAVE_HAPPENED = {literal(note)}")
    lines += ["", ""]
    asserts = [a for check in expectation.checks for a in _assertion(check)]
    if live:
        lines += [
            "def check(result: NodeResult) -> None:",
            *(f"    {a}" for a in asserts),
            "",
            "",
            "@pytest.mark.live",
            '@pytest.mark.skipif("NODEPROOF_LIVE" not in os.environ, reason="calls a real model")',
            f"def {name}() -> None:",
            f"    report = CASE.run_live(check, runs={LIVE_RUNS})",
            "    print(report)",
            "    assert report.failures == 0, str(report)",
        ]
    else:
        lines += [
            "@pytest.mark.xfail(",
            "    strict=True,",
            f"    raises={expected},",
            '    reason="Known bug. Remove this marker with the fix.",',
            ")",
            f"def {name}() -> None:",
            "    result = CASE.run_node()",
            *(f"    {a}" for a in asserts),
        ]
    source = "\n".join(lines) + "\n"
    compile(source, name, "exec")
    return GeneratedTest(
        name=name,
        source=source,
        fixture=fixture,
        expected_exception=(
            "nodeproof.testing:NodeCrashedError"
            if expected == "NodeCrashedError"
            else crashed.type
            if crashed and not live
            else "builtins:AssertionError"
        ),
        live=live,
    )


def literal(value: Any) -> str:
    """A value as Python source, with double quotes where that is plainly safe."""
    if isinstance(value, str) and value.isascii() and value.isprintable():
        return f'"{value}"' if not set(value) & {'"', "\\"} else repr(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{literal(k)}: {literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    return repr(value)


def _assertion(check: Check) -> list[str]:
    if isinstance(check, ToolCalled):
        fields = "".join(f", {literal(name)}" for name in check.args)
        if not check.args:
            return [f"assert result.tool_calls({literal(check.tool)}) != []"]
        return [f"assert {literal(check.args)} in result.tool_calls({literal(check.tool)}{fields})"]
    if isinstance(check, ToolNotCalled):
        return [f"assert result.all_tool_calls({literal(check.tool)}) == []"]
    if isinstance(check, Route):
        return [f"assert result.route == {literal(sorted(check.to))}"]
    if isinstance(check, StateValue):
        path = ", ".join(literal(p) for p in check.path)
        operator = "is" if check.equals is None or isinstance(check.equals, bool) else "=="
        return [f"assert result.state_value({path}) {operator} {literal(check.equals)}"]
    if isinstance(check, NoException):
        return ["assert result.finished"]
    raise NodeproofError("This check cannot be used in a test of one node")


def _exception(name: str) -> tuple[str, str | None]:
    """The exception a test may fail with, and the import it needs."""
    module, _, cls = name.partition(":")
    if name == "builtins:AssertionError":
        return "NodeCrashedError", "from nodeproof.testing import NodeCrashedError"
    if module == "builtins" and isinstance(getattr(builtins, cls, None), type):
        return cls, None
    if not _IDENTIFIER.fullmatch(module) or not _IDENTIFIER.fullmatch(cls) or "." in cls:
        raise NodeproofError(f"Cannot limit the test to the exception {name!r}")
    return cls, f"from {module} import {cls}"


def printable(json_text: str) -> str:
    """Escape invisible characters in JSON, such as ones that reverse the text a reviewer sees."""
    return "".join(c if c.isprintable() or c == "\n" else json.dumps(c)[1:-1] for c in json_text)


def write(test: GeneratedTest, folder: Path, *, replace: bool = False) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    path, fixture = folder / f"{test.name}.py", folder / f"{test.name}.json"
    if not replace and (path.exists() or fixture.exists()):
        raise NodeproofError(f"{path} already exists. Use --replace to write it again")
    path.write_text(test.source, encoding="utf-8", newline="\n")
    fixture.write_text(test.fixture_text(), encoding="utf-8", newline="\n")
    return path, fixture
