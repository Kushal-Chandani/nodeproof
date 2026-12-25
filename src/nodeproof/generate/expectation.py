"""What should have happened, as data. Every check is decided by plain code, never by a model."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nodeproof.models import BoundaryCall, NodeExecution, RunRecord
from nodeproof.serialize import TAG


class _Check(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCalled(_Check):
    kind: Literal["tool_called"] = "tool_called"
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolNotCalled(_Check):
    kind: Literal["tool_not_called"] = "tool_not_called"
    tool: str


class Route(_Check):
    kind: Literal["route"] = "route"
    node: str
    to: list[str] = Field(min_length=1)


class Visited(_Check):
    kind: Literal["visited"] = "visited"
    node: str


class StateValue(_Check):
    kind: Literal["state_value"] = "state_value"
    path: list[str | int] = Field(min_length=1)
    equals: Any


class NoException(_Check):
    kind: Literal["no_exception"] = "no_exception"


Check = Annotated[
    ToolCalled | ToolNotCalled | Route | Visited | StateValue | NoException,
    Field(discriminator="kind"),
]


class Expectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checks: list[Check] = Field(min_length=1)

    @field_validator("checks")
    @classmethod
    def _plain_json(cls, checks: list[Check]) -> list[Check]:
        for check in checks:
            json.dumps(check.model_dump(), allow_nan=False)  # raises ValueError for NaN
        return checks


class Missing:
    """Stands for a state value that is not there."""

    def __repr__(self) -> str:
        return "<missing>"


MISSING = Missing()


def tool_arguments(call: BoundaryCall) -> dict[str, Any]:
    return call.args if isinstance(call.args, dict) else {"input": call.args}


def lookup(state: Any, path: list[str | int] | tuple[str | int, ...]) -> Any:
    """Follow a path into an encoded state, looking inside encoded objects."""
    for step in path:
        while isinstance(state, dict) and TAG in state and "value" in state:
            is_message = state[TAG] == "message"
            state = state["value"]["data"] if is_message else state["value"]
        if isinstance(state, dict) and step in state:
            state = state[str(step)]
        elif isinstance(state, list) and isinstance(step, int) and -len(state) <= step < len(state):
            state = state[step]
        else:
            return MISSING
    return state


def same(left: Any, right: Any) -> bool:
    """Equality that does not treat ``True`` as ``1``."""
    if isinstance(left, Missing) or isinstance(right, Missing):
        return False
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def has_args(call: BoundaryCall, wanted: dict[str, Any]) -> bool:
    actual = tool_arguments(call)
    return all(name in actual and same(actual[name], value) for name, value in wanted.items())


def last_route(executions: list[NodeExecution], node: str) -> list[str] | None:
    routes = [e.route for e in executions if e.node == node and e.route is not None]
    return routes[-1] if routes else None


def evaluate(check: Check, run: RunRecord) -> bool | None:
    """True or False, or None if the run ended too early to know.

    That is a run that met an unrecorded call, or one that still waits for a person.
    """
    stopped = run.status in ("stopped", "paused")
    if isinstance(check, ToolCalled):
        calls = [c for c in run.calls if c.kind == "tool" and c.name == check.tool]
        return True if any(has_args(c, check.args) for c in calls) else (None if stopped else False)
    if isinstance(check, ToolNotCalled):
        if any(c.kind == "tool" and c.name == check.tool for c in run.calls):
            return False
        return None if stopped else True
    if isinstance(check, Visited):
        if any(e.node == check.node for e in run.executions):
            return True
        return None if stopped else False
    if isinstance(check, Route):
        route = last_route(run.executions, check.node)
        if route is not None:
            return sorted(route) == sorted(check.to)
        return None if stopped else False
    if stopped:
        return None
    if isinstance(check, StateValue):
        return same(lookup(run.final_state, check.path), check.equals)
    return run.status != "failed"


def verdict(expectation: Expectation, run: RunRecord) -> bool | None:
    """True if every check holds, False if any fails, None if it cannot be decided."""
    results = [evaluate(check, run) for check in expectation.checks]
    if False in results:
        return False
    return None if None in results else True


def describe(check: Check) -> str:
    if isinstance(check, ToolCalled):
        shown = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in check.args.items())
        return (
            f"tool {check.tool} is called with {shown}" if shown else f"tool {check.tool} is called"
        )
    if isinstance(check, ToolNotCalled):
        return f"tool {check.tool} is not called"
    if isinstance(check, Visited):
        return f"the run reaches node {check.node}"
    if isinstance(check, Route):
        return f"node {check.node} routes to {', '.join(check.to)}"
    if isinstance(check, StateValue):
        path = ".".join(str(p) for p in check.path)
        return f"state {path} is {json.dumps(check.equals, ensure_ascii=False)}"
    return "no exception is raised"
