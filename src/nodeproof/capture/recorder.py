"""Runs the user's graph for real and saves a redacted recording."""

from __future__ import annotations

import subprocess
import threading
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from secrets import token_hex
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphBubbleUp

from nodeproof.boundary import current_node, current_task
from nodeproof.capture.instrument import describe_error
from nodeproof.capture.redact import Redactor
from nodeproof.capture.store import RunStore
from nodeproof.errors import NodeproofError, UnsupportedGraphError
from nodeproof.models import BoundaryCall, CallKind, CodeVersion, RunRecord, RunTrace
from nodeproof.serialize import encode
from nodeproof.session import Driver, GraphFactory, LoggingSession

_inside_call: ContextVar[bool] = ContextVar("nodeproof_recording_call", default=False)


class RecordingSession(LoggingSession):
    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()

    def call(self, kind: CallKind, name: str, args: Any, run: Callable[[Any], Any]) -> Any:
        entry = BoundaryCall(
            node=current_node.get(),
            task_id=current_task.get(),
            kind=kind,
            name=name,
            nested=_inside_call.get(),
            args=encode(args),
        )
        with self._lock:
            self.calls.append(entry)
        token = _inside_call.set(True)
        try:
            result = run(args)
        except GraphBubbleUp as error:
            raise UnsupportedGraphError(
                f"{kind} {name!r} calls interrupt(). Only nodes may do that in this version"
            ) from error
        except Exception as error:
            entry.error = describe_error(error, self.root)
            raise
        finally:
            _inside_call.reset(token)
        entry.response = encode(result)
        return result


def capture_run(
    factory: GraphFactory,
    input: Any,
    *,
    resumes: list[Any] | None = None,
    entrypoint: str,
    store: RunStore,
    new_redactor: Callable[[], Redactor] = Redactor,
    root: Path | None = None,
) -> RunTrace:
    """Run the graph with its real models and tools, then save a redacted trace."""
    from nodeproof.replay.engine import replay_run

    root = root or Path.cwd()
    saver = InMemorySaver()
    started = datetime.now(UTC)
    code = _code_version(root)
    raw = Driver(factory, RecordingSession(), saver, root).run(input, resumes or [])

    # Created after the run, so it also knows secrets the agent loaded into the environment.
    redactor = new_redactor()
    data = raw.model_dump()
    redactor.learn(_agent_values(data))
    trace = RunTrace(
        run_id=f"{started:%Y%m%d-%H%M%S}-{token_hex(3)}",
        created_at=started.isoformat(timespec="seconds"),
        entrypoint=entrypoint,
        code=code,
        versions={p: version(p) for p in ("nodeproof", "langgraph", "langchain-core")},
        record=RunRecord.model_validate(_redact_record(data, redactor)),
        redactions={},
    )
    try:
        trace.replay_problems = replay_run(
            trace, factory, root=root, new_redactor=new_redactor
        ).differences
    except NodeproofError as error:
        trace.replay_problems = [f"{type(error).__name__}: {redactor.text(str(error))}"]
    store.save(trace, saver, redactor)
    return trace


def _agent_values(record: dict[str, Any]) -> list[Any]:
    values = [record["input"], record["resumes"], record["final_state"]]
    values += [v for e in record["executions"] for v in (e["input"], e["output"])]
    return values + [v for c in record["calls"] for v in (c["args"], c["response"])]


def _redact_record(record: dict[str, Any], redactor: Redactor) -> dict[str, Any]:
    def error(info: dict[str, Any] | None) -> dict[str, Any] | None:
        if info is None:
            return None
        return {
            **info,
            "message": redactor.text(info["message"]),
            "value": redactor.apply(info["value"]),
        }

    def clean(item: dict[str, Any], *names: str) -> dict[str, Any]:
        return {
            **item,
            **{n: redactor.apply(item[n]) for n in names},
            "error": error(item["error"]),
        }

    out = clean(record, "input", "resumes", "final_state")
    out["executions"] = [clean(e, "input", "output") for e in record["executions"]]
    out["calls"] = [clean(c, "args", "response") for c in record["calls"]]
    return out


def _code_version(root: Path) -> CodeVersion:
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(  # noqa: S603
                ["git", *args],  # noqa: S607
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain") if commit else None
    return CodeVersion(commit=commit, dirty=None if changes is None else bool(changes))
