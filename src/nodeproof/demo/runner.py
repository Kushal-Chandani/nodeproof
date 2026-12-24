"""Runs the demo agent on a scenario and reports the outcome."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from .cases import Case, Outcome, Refund, Scenario, load_build_graph, write_agent
from .refund_agent.tools import Backend
from .scripted_model import ScriptedModel

MAX_PAUSES = 5


class RunResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    outcome: Outcome
    path: list[str]
    exception: Exception | None = None


def run_scenario(build_graph: Callable[..., Any], scenario: Scenario) -> RunResult:
    backend = Backend()
    graph = build_graph(ScriptedModel(), backend).compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "demo"}}
    path: list[str] = []
    approvals = 0
    exception: Exception | None = None
    step: Any = scenario.input
    try:
        while step is not None:
            paused = False
            for update in graph.stream(step, config, stream_mode="updates"):
                paused = paused or "__interrupt__" in update
                path.extend(name for name in update if name != "__interrupt__")
            step = None
            if paused:
                approvals += 1
                if scenario.approval is None or approvals > MAX_PAUSES:
                    break
                step = Command(resume=scenario.approval)
    except Exception as error:  # the agent's own failure is the result we want
        exception = error

    outcome = Outcome(
        resolution=graph.get_state(config).values.get("resolution"),
        refunds=[
            Refund(order_id=r["order_id"], amount_cents=r["amount_cents"]) for r in backend.refunds
        ],
        approvals_requested=approvals,
        error=type(exception).__name__ if exception else None,
    )
    return RunResult(outcome=outcome, path=path, exception=exception)


def run_case(case: Case, *, fixed: bool = False) -> RunResult:
    with tempfile.TemporaryDirectory(prefix="agent-") as folder:
        package = write_agent(Path(folder), [] if fixed else case.edits)
        return run_scenario(load_build_graph(package), case.scenario)


def differences(expected: Outcome, actual: Outcome) -> list[str]:
    """Names of the outcome fields that do not match."""
    return [n for n in Outcome.model_fields if getattr(expected, n) != getattr(actual, n)]
