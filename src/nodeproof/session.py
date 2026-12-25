"""Runs an instrumented graph, live or in replay, and returns what happened."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command

from nodeproof.boundary import Session, intercept
from nodeproof.capture.instrument import NodeLog, describe_error, instrument
from nodeproof.errors import NodeproofError, UnreplayableValueError, UnsupportedGraphError
from nodeproof.models import BoundaryCall, Correction, RunRecord, RunStatus
from nodeproof.serialize import encode

GraphFactory = Callable[[], Any]
THREAD = "run"
CONFIG: RunnableConfig = {"configurable": {"thread_id": THREAD}}


def _is_checkpoint_problem(error: Exception) -> bool:
    """True if our checkpointer failed, which is not the agent's fault."""
    frames = traceback.extract_tb(error.__traceback__)
    return bool(frames) and "/langgraph/checkpoint/" in frames[-1].filename.replace("\\", "/")


class LoggingSession(Session):
    """A session that keeps a list of the calls it saw."""

    def __init__(self) -> None:
        self.calls: list[BoundaryCall] = []
        self.root = Path.cwd()
        self.failure: NodeproofError | None = None


@dataclass
class Driver:
    factory: GraphFactory
    session: LoggingSession
    saver: BaseCheckpointSaver[Any]
    root: Path
    correction: Correction | None = None
    only_node: str | None = None
    """Start at this node and stop after it."""
    partial: bool = False
    """Return what happened so far if a call has no answer, instead of raising."""
    exception: Exception | None = None

    def run(
        self, input: Any, resumes: list[Any], *, from_checkpoint: str | None = None
    ) -> RunRecord:
        self.session.root = self.root
        log = NodeLog(self.root, self.correction)
        builder = self.factory()
        if self.only_node is not None:
            _start_at(builder, self.only_node)
        graph = instrument(builder, log).compile(
            checkpointer=self.saver,
            interrupt_after=[self.only_node] if self.only_node is not None else None,
        )
        encoded_input, encoded_resumes = encode(input), encode(resumes)
        pending = list(resumes)
        first = CONFIG
        if from_checkpoint is not None:
            first = {"configurable": {"thread_id": THREAD, "checkpoint_id": from_checkpoint}}
        failure: Exception | None = None
        status: RunStatus = "completed"
        with intercept(self.session):
            try:
                graph.invoke(input, first, durability="sync")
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
                if not (self.partial and self.session.failure):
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
        if self.session.failure is not None and self.partial:
            failure, status = None, "stopped"
        if pending and not (self.partial or status == "failed"):
            raise NodeproofError(
                f"{len(pending)} resume value(s) were not used, because the run did not pause again"
            )

        self.exception = failure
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


def _start_at(builder: Any, node: str) -> None:
    """Rewire only the entry of the graph. The node and its outgoing routes stay as they are."""
    if not isinstance(builder, StateGraph):
        return  # instrument() reports this
    if node not in builder.nodes:
        raise NodeproofError(f"The graph has no node {node!r}. It has: {', '.join(builder.nodes)}")
    builder.edges = {edge for edge in builder.edges if edge[0] != START}
    builder.branches.pop(START, None)
    builder.input_schema = builder.state_schema
    builder.add_edge(START, node)
