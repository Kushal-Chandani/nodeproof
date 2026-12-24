"""Runs an instrumented graph, live or in replay, and returns what happened."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from nodeproof.boundary import Session, intercept
from nodeproof.capture.instrument import NodeLog, describe_error, instrument
from nodeproof.errors import NodeproofError, UnreplayableValueError, UnsupportedGraphError
from nodeproof.models import BoundaryCall, RunRecord, RunStatus
from nodeproof.serialize import encode

GraphFactory = Callable[[], Any]
CONFIG: RunnableConfig = {"configurable": {"thread_id": "run"}}


def _is_checkpoint_problem(error: Exception) -> bool:
    """True if our checkpointer failed, which is not the agent's fault."""
    frames = traceback.extract_tb(error.__traceback__)
    return bool(frames) and "/langgraph/checkpoint/" in frames[-1].filename.replace("\\", "/")


class LoggingSession(Session):
    """A session that keeps a list of the calls it saw."""

    def __init__(self) -> None:
        self.calls: list[BoundaryCall] = []
        self.root = Path.cwd()


@dataclass
class Driver:
    factory: GraphFactory
    session: LoggingSession
    saver: BaseCheckpointSaver[Any]
    root: Path

    def run(self, input: Any, resumes: list[Any]) -> RunRecord:
        self.session.root = self.root
        log = NodeLog(self.root)
        graph = instrument(self.factory(), log).compile(checkpointer=self.saver)
        encoded_input, encoded_resumes = encode(input), encode(resumes)
        pending = list(resumes)
        failure: Exception | None = None
        status: RunStatus = "completed"
        with intercept(self.session):
            try:
                graph.invoke(input, CONFIG, durability="sync")
                while waiting := graph.get_state(CONFIG).interrupts:
                    if len(waiting) > 1:
                        raise UnsupportedGraphError(
                            "The graph paused at several interrupts at once, which is not supported"
                        )
                    if not pending:
                        status = "paused"
                        break
                    graph.invoke(Command(resume=pending.pop(0)), CONFIG, durability="sync")
            except NodeproofError:
                raise
            except Exception as error:  # the agent's failure is the result
                if log.unsupported is not None:
                    raise log.unsupported from error
                if _is_checkpoint_problem(error):
                    raise UnreplayableValueError(
                        f"LangGraph cannot save this graph's state: {error}. "
                        "State must hold serializable values to be recorded"
                    ) from error
                failure, status = error, "failed"
        if pending:
            raise NodeproofError(
                f"{len(pending)} resume value(s) were not used, because the run did not pause again"
            )

        history = list(graph.get_state_history(CONFIG))
        checkpoint_of = {
            task.id: snapshot.config["configurable"]["checkpoint_id"]
            for snapshot in history
            for task in snapshot.tasks
        }
        for execution in log.executions:
            execution.checkpoint_id = checkpoint_of.get(execution.task_id)
        return RunRecord(
            status=status,
            input=encoded_input,
            resumes=encoded_resumes,
            executions=log.executions,
            calls=self.session.calls,
            final_state=encode(history[0].values) if history else None,
            error=describe_error(failure, self.root) if failure else None,
        )
