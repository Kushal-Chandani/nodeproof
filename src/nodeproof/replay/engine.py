"""Runs the user's real node code against recorded model and tool answers."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langsmith.run_helpers import tracing_context
from pydantic import BaseModel

from nodeproof.boundary import active_correction, current_node, current_task
from nodeproof.capture.instrument import describe_error
from nodeproof.capture.redact import Redactor, without_numbers
from nodeproof.errors import NodeproofError, UnrecordedCallError
from nodeproof.llm.base import CallBudget
from nodeproof.models import BoundaryCall, CallKind, ErrorInfo, RunRecord, RunTrace
from nodeproof.replay.guards import allow_side_effects, block_side_effects
from nodeproof.replay.matcher import Matcher, as_text
from nodeproof.serialize import decode, encode
from nodeproof.session import Driver, GraphFactory, LoggingSession

_inside_call: ContextVar[bool] = ContextVar("nodeproof_replaying_call", default=False)

NewRedactor = Callable[[], Redactor]


class ReplayResult(BaseModel):
    record: RunRecord
    differences: list[str]


class ReplaySession(LoggingSession):
    """Answers calls from the recording, and makes real ones only where explicitly allowed."""

    def __init__(
        self,
        recorded: list[BoundaryCall],
        *,
        allow_tools: frozenset[str] = frozenset(),
        live_models: bool = False,
        prefer_recorded: bool = False,
        fresh_models_except: str | None = None,
        budget: CallBudget | None = None,
        new_redactor: NewRedactor = Redactor,
    ) -> None:
        """``prefer_recorded`` goes live only if there is no recording.

        ``fresh_models_except`` makes an exception to that: models are asked again, apart from
        those that the named node calls.
        """
        super().__init__()
        self._matcher = Matcher(recorded)
        self._allow_tools = allow_tools
        self._live_models = live_models
        self._prefer_recorded = prefer_recorded
        self._fresh_models_except = fresh_models_except
        self._budget = budget
        self._new_redactor = new_redactor
        self._lock = threading.Lock()

    def call(self, kind: CallKind, name: str, args: Any, run: Callable[[Any], Any]) -> Any:
        correction = active_correction.get()
        if kind == "tool" and correction is not None and name in correction.tool_args:
            if not isinstance(args, dict):
                raise NodeproofError(f"Tool {name!r} takes a single value, which cannot be edited")
            args = {**args, **decode(correction.tool_args[name])}
        entry = BoundaryCall(
            node=current_node.get(),
            task_id=current_task.get(),
            kind=kind,
            name=name,
            nested=_inside_call.get(),
            args=encode(args),
            origin="replayed",
        )
        may_go_live = self._live_models if kind == "model" else name in self._allow_tools
        fresh = kind == "model" and self._fresh_models_except not in (None, entry.node)
        with self._lock:
            # Log the attempt first, so it can be inspected even if there is no answer.
            self.calls.append(entry)
            if self.failure is not None:
                raise self.failure
            if not may_go_live or (self._prefer_recorded and not fresh):
                recorded = self._matcher.take(entry, self._new_redactor())
                if recorded is not None or not may_go_live:
                    return self._answer(entry, recorded)
            if kind == "model" and self._budget is not None:
                try:
                    self._budget.spend()
                except NodeproofError as error:
                    self.failure = error
                    raise
        return self._run_live(entry, args, run)

    def _answer(self, entry: BoundaryCall, recorded: BoundaryCall | None) -> Any:
        if recorded is None:
            shown = json.dumps(self._new_redactor()(entry.args), ensure_ascii=False)
            self.failure = UnrecordedCallError(
                f"No recording for {entry.kind} {entry.name!r} called from node {entry.node!r} "
                f"with {shown[:300]}. Replay never makes real calls on its own"
            )
            raise self.failure
        if recorded.origin == "human":
            entry.origin = "human"
        try:
            if recorded.error is not None:
                entry.error = recorded.error
                raise decode(recorded.error.value)
            entry.response = recorded.response
            return decode(recorded.response)
        except NodeproofError as error:
            self.failure = error
            raise

    def _run_live(self, entry: BoundaryCall, args: Any, run: Callable[[Any], Any]) -> Any:
        entry.origin = "live"
        token = _inside_call.set(True)
        try:
            with allow_side_effects():
                result = run(args)
        except Exception as error:
            entry.error = describe_error(error, self.root)
            raise
        finally:
            _inside_call.reset(token)
        entry.response = encode(result)
        return result


def replay_run(
    trace: RunTrace,
    factory: GraphFactory,
    *,
    allow_tools: frozenset[str] = frozenset(),
    root: Path | None = None,
    new_redactor: NewRedactor = Redactor,
) -> ReplayResult:
    """Replay a trace from its input. Raises if any call has no recording."""
    recorded = trace.record
    session = ReplaySession(recorded.calls, allow_tools=allow_tools, new_redactor=new_redactor)
    driver = Driver(factory, session, InMemorySaver(), root or Path.cwd())
    record = drive(driver, decode(recorded.input), decode(recorded.resumes))
    return ReplayResult(record=record, differences=compare(recorded, record, new_redactor()))


def drive(driver: Driver, input: Any, resumes: list[Any]) -> RunRecord:
    """Run with side effects blocked. The agent may catch our errors, so check for them after."""
    with block_side_effects() as guard, tracing_context(enabled=False):
        try:
            record = driver.run(input, resumes)
        except NodeproofError as error:
            raise driver.session.failure or guard.violation or error from None
    if guard.violation:
        raise guard.violation
    if driver.session.failure and not driver.partial:
        raise driver.session.failure
    return record


def compare(recorded: RunRecord, replayed: RunRecord, redactor: Redactor) -> list[str]:
    """Describe how two runs differ. Order between parallel nodes does not count."""

    def text(value: Any) -> str:
        return without_numbers(as_text(redactor(value)))

    def error(info: ErrorInfo | None) -> tuple[str, str] | None:
        return (info.type, text(info.message)) if info else None

    def path(run: RunRecord) -> list[Any]:
        steps = [
            (e.step, e.node, e.status, e.route or [], text(e.output), error(e.error))
            for e in run.executions
        ]
        return sorted(steps, key=lambda s: s[:2])

    def calls(run: RunRecord) -> dict[str, list[Any]]:
        by_node: dict[str, list[Any]] = {}
        for c in run.calls:
            if c.nested:  # never reached in replay, because the outer call is stubbed
                continue
            by_node.setdefault(str(c.node), []).append(
                (c.kind, c.name, text(c.args), text(c.response), error(c.error))
            )
        return by_node

    checks = {
        "status": (recorded.status, replayed.status),
        "error": (error(recorded.error), error(replayed.error)),
        "node executions": (path(recorded), path(replayed)),
        "model and tool calls": (calls(recorded), calls(replayed)),
        "final state": (text(recorded.final_state), text(replayed.final_state)),
    }
    return [f"{name} differs from the recording" for name, (a, b) in checks.items() if a != b]
