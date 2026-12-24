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

from nodeproof.boundary import current_node
from nodeproof.capture.instrument import describe_error
from nodeproof.capture.redact import Redactor, without_numbers
from nodeproof.errors import NodeproofError, UnrecordedCallError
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
    def __init__(
        self, recorded: list[BoundaryCall], allow_tools: frozenset[str], new_redactor: NewRedactor
    ) -> None:
        super().__init__()
        self._matcher = Matcher(recorded)
        self._allow_tools = allow_tools
        self._new_redactor = new_redactor
        self._lock = threading.Lock()
        self.failure: NodeproofError | None = None

    def call(self, kind: CallKind, name: str, args: Any, run: Callable[[], Any]) -> Any:
        entry = BoundaryCall(
            node=current_node.get(),
            kind=kind,
            name=name,
            nested=_inside_call.get(),
            args=encode(args),
            origin="replayed",
        )
        with self._lock:
            # Log the attempt first, so it can be inspected even if there is no answer.
            self.calls.append(entry)
            if self.failure is not None:
                raise self.failure
            if not (kind == "tool" and name in self._allow_tools):
                return self._answer(entry)
        return self._run_live(entry, run)

    def _answer(self, entry: BoundaryCall) -> Any:
        redactor = self._new_redactor()
        recorded = self._matcher.take(entry, redactor)
        if recorded is None:
            shown = json.dumps(redactor(entry.args), ensure_ascii=False)
            self.failure = UnrecordedCallError(
                f"No recording for {entry.kind} {entry.name!r} called from node {entry.node!r} "
                f"with {shown[:300]}. Replay never makes real calls on its own"
            )
            raise self.failure
        try:
            if recorded.error is not None:
                entry.error = recorded.error
                raise decode(recorded.error.value)
            entry.response = recorded.response
            return decode(recorded.response)
        except NodeproofError as error:
            self.failure = error
            raise

    def _run_live(self, entry: BoundaryCall, run: Callable[[], Any]) -> Any:
        entry.origin = "live"
        token = _inside_call.set(True)
        try:
            with allow_side_effects():
                result = run()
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
    session = ReplaySession(recorded.calls, allow_tools, new_redactor)
    with block_side_effects() as guard, tracing_context(enabled=False):
        driver = Driver(factory, session, InMemorySaver(), root or Path.cwd())
        try:
            record = driver.run(decode(recorded.input), decode(recorded.resumes))
        except NodeproofError as error:
            raise session.failure or guard.violation or error from None
    # The agent may have caught these, so check even after a normal finish.
    if problem := session.failure or guard.violation:
        raise problem
    return ReplayResult(record=record, differences=compare(recorded, record, new_redactor()))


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
