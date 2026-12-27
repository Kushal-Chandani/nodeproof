"""Wraps the nodes and routes of an uncompiled graph so each run is recorded."""

from __future__ import annotations

import dataclasses
import threading
import traceback
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.errors import GraphBubbleUp
from langgraph.graph import StateGraph
from langgraph.types import Command

from nodeproof.boundary import active_correction, current_node, current_task
from nodeproof.errors import NodeproofError, UnsupportedGraphError
from nodeproof.models import Correction, ErrorInfo, Frame, NodeExecution
from nodeproof.serialize import class_name, contains_send, decode, encode, without_address


def describe_error(error: BaseException, root: Path) -> ErrorInfo:
    return ErrorInfo(
        type=class_name(type(error)),
        message=without_address(str(error)),
        value=encode(error),
        frames=[
            Frame(file=_short_path(f.filename, root), line=f.lineno or 0, function=f.name)
            for f in traceback.extract_tb(error.__traceback__)
        ],
    )


def _short_path(filename: str, root: Path) -> str:
    """A path without the user's home folder in it."""
    path = Path(filename)
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        parts = path.parts
        if "site-packages" in parts:
            return "/".join(parts[parts.index("site-packages") + 1 :])
        return path.name


class NodeLog:
    """Collects node executions, in the order they start."""

    def __init__(self, root: Path, correction: Correction | None = None) -> None:
        self.root = root
        self._correction = correction
        self._corrected_task: str | None = None
        self.executions: list[NodeExecution] = []
        self.unsupported: UnsupportedGraphError | None = None
        self._latest: dict[str, NodeExecution] = {}
        self._lock = threading.Lock()

    def start(self, node: str, state: Any, config: RunnableConfig) -> NodeExecution:
        execution = NodeExecution(
            node=node,
            step=config["metadata"]["langgraph_step"],
            task_id=_task_id(config),
            input=encode(state),
        )
        with self._lock:
            self.executions.append(execution)
            self._latest[execution.task_id] = execution
        return execution

    def latest(self, config: RunnableConfig) -> NodeExecution:
        with self._lock:
            return self._latest[_task_id(config)]

    def correction_for(self, node: str, config: RunnableConfig) -> Correction | None:
        """The correction, if this is the first task that runs its node."""
        if self._correction is None or self._correction.node != node:
            return None
        task = _task_id(config)
        self._corrected_task = self._corrected_task or task
        return self._correction if self._corrected_task == task else None

    def refuse_send(self, node: str) -> UnsupportedGraphError:
        self.unsupported = UnsupportedGraphError(
            f"Node {node!r} uses Send, which is not supported in this version"
        )
        return self.unsupported


def _task_id(config: RunnableConfig) -> str:
    return str(config["configurable"]["checkpoint_ns"]).rsplit(":", 1)[-1]


class _Node(Runnable[Any, Any]):
    def __init__(self, node: str, inner: Runnable[Any, Any], log: NodeLog, routed: bool) -> None:
        self.node, self.inner, self.log, self.routed = node, inner, log, routed

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        assert config is not None
        execution = self.log.start(self.node, input, config)
        correction = self.log.correction_for(self.node, config)
        tokens = _enter(self.node, execution.task_id, correction)
        try:
            if correction is not None and correction.replaces_node:
                output = decode(correction.output)
            else:
                output = self.inner.invoke(input, config, **kwargs)
                if correction is not None and correction.output is not None:
                    output = _with_fields(output, decode(correction.output))
            if correction is not None and correction.route and not self.routed:
                update = output.update if isinstance(output, Command) else output
                output = Command(update=update, goto=correction.route)
        except GraphBubbleUp:
            execution.status = "interrupted"
            raise
        except Exception as error:
            execution.status = "error"
            execution.error = describe_error(error, self.log.root)
            raise
        finally:
            _leave(tokens)
        if contains_send(output):
            raise self.log.refuse_send(self.node)
        execution.output = encode(output)
        if isinstance(output, Command) and output.goto:
            goto = output.goto
            execution.route = [
                str(g) for g in (goto if isinstance(goto, (list, tuple)) else [goto])
            ]
        return output


def _with_fields(output: Any, fields: dict[str, Any]) -> Any:
    """What the node wrote, with some fields replaced."""
    if isinstance(output, Command):
        return dataclasses.replace(output, update=_with_fields(output.update, fields))
    if output is not None and not isinstance(output, dict):
        raise NodeproofError(f"A {type(output).__name__} from a node cannot be corrected in part")
    return {**(output or {}), **fields}


class _Route(Runnable[Any, Any]):
    def __init__(
        self, node: str, inner: Runnable[Any, Any], ends: dict[Any, str] | None, log: NodeLog
    ) -> None:
        self.node, self.inner, self.ends, self.log = node, inner, ends or {}, log

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        assert config is not None
        # The START route has no node of its own.
        execution = None if self.node == "__start__" else self.log.latest(config)
        correction = None if execution is None else self.log.correction_for(self.node, config)
        tokens = _enter(self.node, _task_id(config), correction)
        try:
            if correction is not None and correction.route:
                result: Any = [self._key_for(target) for target in correction.route]
            else:
                result = self.inner.invoke(input, config, **kwargs)
        except Exception as error:
            if execution is not None:
                execution.status = "error"
                execution.error = describe_error(error, self.log.root)
            raise
        finally:
            _leave(tokens)
        if contains_send(result):
            raise self.log.refuse_send(self.node)
        if execution is not None:
            chosen = result if isinstance(result, (list, tuple)) else [result]
            names = [str(self.ends.get(c, c)) for c in chosen]
            execution.route = [*(execution.route or []), *names]
        return result

    def _key_for(self, target: str) -> Any:
        """The value the routing function would return to reach ``target``."""
        if not self.ends:
            return target
        for value, node in self.ends.items():
            if node == target:
                return value
        raise NodeproofError(f"Node {self.node!r} has no route to {target!r}")


def _enter(node: str, task: str, correction: Correction | None) -> list[tuple[Any, Any]]:
    values: tuple[tuple[ContextVar[Any], Any], ...] = (
        (current_node, node),
        (current_task, task),
        (active_correction, correction),
    )
    return [(variable, variable.set(value)) for variable, value in values]


def _leave(tokens: list[tuple[Any, Any]]) -> None:
    for variable, token in tokens:
        variable.reset(token)


def instrument(graph: Any, log: NodeLog) -> StateGraph[Any, Any, Any, Any]:
    """Wrap every node and conditional edge in place, and return the graph."""
    if not isinstance(graph, StateGraph):
        hint = " Return the builder and leave out .compile()." if hasattr(graph, "builder") else ""
        raise UnsupportedGraphError(
            f"The graph factory returned {type(graph).__name__}, "
            f"not an uncompiled StateGraph.{hint}"
        )
    for name, spec in graph.nodes.items():
        _refuse_async(name, spec.runnable)
        spec.runnable = _Node(name, spec.runnable, log, bool(graph.branches.get(name)))  # type: ignore[arg-type]
    for source, branches in graph.branches.items():
        for key, branch in list(branches.items()):
            _refuse_async(source, branch.path)
            branches[key] = branch._replace(path=_Route(source, branch.path, branch.ends, log))
    return graph


def _refuse_async(name: str, runnable: Any) -> None:
    if getattr(runnable, "func", True) is None and getattr(runnable, "afunc", None) is not None:
        raise UnsupportedGraphError(f"Node {name!r} is async, which is not supported yet")
