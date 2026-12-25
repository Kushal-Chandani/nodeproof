"""What generated tests import. It runs one real node of your graph from a saved state.

Tools are always answered from the fixture. Models are too, except in ``run_live``.
"""

from __future__ import annotations

import inspect
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict

from nodeproof.config import load_factory
from nodeproof.errors import NodeproofError
from nodeproof.generate.expectation import MISSING, last_route, lookup, same, tool_arguments
from nodeproof.models import BoundaryCall, Correction, RunRecord
from nodeproof.replay.engine import ReplaySession, drive
from nodeproof.serialize import decode
from nodeproof.session import Driver, GraphFactory

__all__ = ["MISSING", "LiveReport", "NodeCase", "NodeCrashedError", "NodeResult", "load_case"]


class NodeCrashedError(NodeproofError):
    """The node itself raised AssertionError, which would look like a failed check."""


class ModelCallError(NodeproofError):
    """A live model call failed, so the run says nothing about the agent."""


class Fixture(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    entrypoint: str
    paths: list[str]
    node: str
    state: Any
    resumes: list[Any]
    calls: list[BoundaryCall]


@dataclass
class _Overrides:
    """Set only by ``nodeproof verify``, through its own pytest plugin."""

    root: Path | None = None
    correction: Correction | None = None
    live_reports: list[LiveReport] = field(default_factory=list)
    stopped_early: bool = False


overrides = _Overrides()


class NodeResult:
    """What one node did."""

    def __init__(self, node: str, record: RunRecord, stopped_by: NodeproofError | None) -> None:
        self._node, self._record, self._stopped_by = node, record, stopped_by

    def _need_finished(self) -> None:
        if self._stopped_by is not None:
            raise self._stopped_by

    def tool_calls(self, tool: str, *fields: str) -> list[dict[str, Any]]:
        """Arguments of each call the node made to a tool, limited to ``fields`` if given.

        Includes a call that had no recorded answer, because its arguments are still known.
        """
        calls = [
            tool_arguments(c) for c in self._record.calls if c.kind == "tool" and c.name == tool
        ]
        return [{f: c.get(f, MISSING) for f in fields} if fields else c for c in calls]

    def all_tool_calls(self, tool: str) -> list[dict[str, Any]]:
        """Like ``tool_calls``, but only if the node ran to its end."""
        self._need_finished()
        return self.tool_calls(tool)

    @property
    def route(self) -> list[str] | None:
        """The nodes chosen to run next."""
        self._need_finished()
        route = last_route(self._record.executions, self._node)
        return sorted(route) if route is not None else None

    def state_value(self, *path: str | int) -> Any:
        """A value in the state after the node, or ``MISSING``."""
        self._need_finished()
        return lookup(self._record.final_state, path)

    @property
    def finished(self) -> bool:
        self._need_finished()
        return True


@dataclass(frozen=True)
class LiveReport:
    """Results of repeated live runs. They estimate a failure rate and prove nothing."""

    runs: int
    failures: int
    crashes: dict[str, int] = field(default_factory=dict)
    """How many of the failures were an exception in the node, not a failed check."""

    @property
    def interval(self) -> tuple[float, float]:
        """95% Wilson confidence interval for the failure rate."""
        return wilson(self.failures, self.runs)

    def __str__(self) -> str:
        low, high = self.interval
        crashed = ", ".join(f"{n} by crashing with {name}" for name, n in self.crashes.items())
        return (
            f"{self.failures} of {self.runs} live runs failed{', ' + crashed if crashed else ''} "
            f"(95% confidence interval {low:.0%} to {high:.0%})"
        )


def wilson(count: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("At least one run is needed")
    share, spread = count / total, z * z / total
    middle = (share + spread / 2) / (1 + spread)
    half = z * math.sqrt(share * (1 - share) / total + spread / (4 * total)) / (1 + spread)
    return max(0.0, middle - half), min(1.0, middle + half)


class NodeCase:
    def __init__(self, fixture: Fixture, root: Path) -> None:
        self.fixture, self.root = fixture, root

    def run_node(self) -> NodeResult:
        """Run the real node with recorded answers. Raises whatever the node raises."""
        return self._run(live=False)

    def run_live(self, check: Callable[[NodeResult], None], *, runs: int) -> LiveReport:
        """Run the node ``runs`` times with its real model. ``check`` raises AssertionError."""
        failures = 0
        crashes: Counter[str] = Counter()
        for _ in range(runs):
            try:
                result = self._run(live=True)
            except NodeproofError as error:
                if not isinstance(error, NodeCrashedError):
                    raise  # a problem with the setup or the model service, not the agent
                crashes["AssertionError"] += 1
                continue
            except Exception as error:
                crashes[type(error).__name__] += 1
                continue
            try:
                check(result)
            except AssertionError:
                failures += 1
        report = LiveReport(runs, failures + crashes.total(), dict(crashes))
        overrides.live_reports.append(report)
        return report

    def _run(self, *, live: bool) -> NodeResult:
        root = overrides.root or self.root
        factory = load_factory(self.fixture.entrypoint, root, self.fixture.paths)
        if overrides.root is not None:
            _check_loaded_from(factory, root)
        session = ReplaySession(self.fixture.calls, live_models=live)
        driver = Driver(
            factory,
            session,
            InMemorySaver(),
            root,
            correction=overrides.correction,
            only_node=self.fixture.node,
            partial=True,
        )
        record = drive(driver, decode(self.fixture.state), decode(self.fixture.resumes))
        seen = record.executions[0].input if record.executions else None
        if not same(seen, self.fixture.state):
            raise NodeproofError(
                f"The saved state of node {self.fixture.node!r} cannot be rebuilt. "
                "The state's fields or reducers may have changed since the run was captured"
            )
        broken = [c for c in record.calls if c.kind == "model" and c.origin == "live" and c.error]
        if broken and broken[0].error:
            raise ModelCallError(f"A live model call failed: {broken[0].error.message}")
        if isinstance(driver.exception, AssertionError):
            raise NodeCrashedError(f"AssertionError in the agent: {driver.exception}")
        if driver.exception is not None:
            raise driver.exception
        overrides.stopped_early = overrides.stopped_early or session.failure is not None
        return NodeResult(self.fixture.node, record, session.failure)


def _check_loaded_from(factory: GraphFactory, root: Path) -> None:
    file = inspect.getsourcefile(factory)
    if file is None or not Path(file).resolve().is_relative_to(root.resolve()):
        raise NodeproofError(
            f"The graph was imported from {file}, not from {root}. "
            "Set `paths` in nodeproof.toml to the folder that holds the package"
        )


def load_case(test_file: str, root: str) -> NodeCase:
    """Load the fixture next to a test. ``root`` is the project, relative to the test's folder."""
    path = Path(test_file).resolve()
    fixture = Fixture.model_validate_json(path.with_suffix(".json").read_text(encoding="utf-8"))
    return NodeCase(fixture, (path.parent / root).resolve())
