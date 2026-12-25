"""Where nodeproof meets the agent's model and tool calls.

LangChain models and tools are intercepted automatically while a session is active. Plain
functions need ``@record_tool`` or ``@record_model``.
"""

from __future__ import annotations

import functools
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ParamSpec, TypeVar, cast

from nodeproof.errors import NodeproofError, UnsupportedGraphError
from nodeproof.models import CallKind, Correction

P = ParamSpec("P")
R = TypeVar("R")

current_node: ContextVar[str | None] = ContextVar("nodeproof_node", default=None)
current_task: ContextVar[str | None] = ContextVar("nodeproof_task", default=None)
active_correction: ContextVar[Correction | None] = ContextVar("nodeproof_correction", default=None)
_active: Session | None = None


class Session(ABC):
    """Receives every model and tool call while it is active."""

    @abstractmethod
    def call(self, kind: CallKind, name: str, args: Any, run: Callable[[Any], Any]) -> Any:
        """Handle one call. ``run`` makes the real call with the arguments it is given."""


def record_tool(function: Callable[P, R]) -> Callable[P, R]:
    """Mark a plain function as a tool, so it is recorded and stubbed during replay."""
    return _record("tool", function)


def record_model(function: Callable[P, R]) -> Callable[P, R]:
    """Mark a plain function as a model call, so it is recorded and stubbed during replay."""
    return _record("model", function)


def _record(kind: CallKind, function: Callable[P, R]) -> Callable[P, R]:
    if inspect.iscoroutinefunction(function) or inspect.isasyncgenfunction(function):
        raise UnsupportedGraphError(f"{function.__qualname__} is async, which is not supported yet")
    if inspect.isgeneratorfunction(function):
        raise UnsupportedGraphError(f"{function.__qualname__} is a generator, not supported yet")
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if _active is None:
            return function(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()

        def run(arguments: dict[str, Any]) -> Any:
            bound.arguments.update(arguments)
            return function(*bound.args, **bound.kwargs)

        result = _active.call(kind, function.__name__, dict(bound.arguments), run)
        return cast(R, result)

    return wrapper


@contextmanager
def intercept(session: Session) -> Iterator[None]:
    """Route all LangChain model and tool calls in this process through ``session``."""
    from langchain_core.language_models import BaseChatModel
    from langchain_core.language_models.llms import BaseLLM
    from langchain_core.tools import BaseTool

    global _active
    if _active is not None:
        raise NodeproofError("Another capture or replay is already running in this process")
    undo: list[tuple[Any, str, Any]] = []

    def patch(base: Any, method: str, make: Callable[[Any], Any]) -> None:
        # Subclasses that override the method would otherwise slip through.
        for cls in _with_subclasses(base):
            if method in cls.__dict__:
                original = cls.__dict__[method]
                undo.append((cls, method, original))
                setattr(cls, method, make(original))

    _active = session
    try:
        patch(BaseTool, "run", _tool_run)
        patch(BaseChatModel, "generate", _model_generate)
        unsupported: list[tuple[Any, tuple[str, ...]]] = [
            (BaseTool, ("arun",)),
            (BaseChatModel, ("agenerate", "stream", "astream")),
            (BaseLLM, ("generate", "agenerate", "stream", "astream")),
        ]
        for base, names in unsupported:
            for name in names:
                patch(base, name, _unsupported(f"{base.__name__}.{name}"))
        yield
    finally:
        for cls, method, original in reversed(undo):
            setattr(cls, method, original)
        _active = None


def _with_subclasses(base: Any) -> set[Any]:
    found: set[Any] = {base}
    for cls in type.__subclasses__(base):
        found |= _with_subclasses(cls)
    return found


def _tool_run(original: Any) -> Any:
    from langchain_core.messages import ToolMessage

    @functools.wraps(original)
    def run(self: Any, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        assert _active is not None
        result = _active.call(
            "tool", self.name, tool_input, lambda given: original(self, given, *args, **kwargs)
        )
        call_id = kwargs.get("tool_call_id")
        if isinstance(result, ToolMessage) and call_id and result.tool_call_id != call_id:
            return result.model_copy(update={"tool_call_id": call_id})
        return result

    return run


def _model_generate(original: Any) -> Any:
    from langchain_core.outputs import ChatGeneration, LLMResult

    not_part_of_request = {"callbacks", "tags", "metadata", "run_name", "run_id"}

    @functools.wraps(original)
    def generate(
        self: Any, messages: Any, stop: Any = None, callbacks: Any = None, **kwargs: Any
    ) -> Any:
        assert _active is not None
        extra = {k: v for k, v in kwargs.items() if k not in not_part_of_request}

        def run(_: Any) -> dict[str, Any]:
            result = original(self, messages, stop, callbacks, **kwargs)
            return {
                "generations": [
                    [{"message": g.message, "info": g.generation_info} for g in group]
                    for group in result.generations
                ],
                "llm_output": result.llm_output,
            }

        name = getattr(self, "model_name", None) or getattr(self, "model", None)
        label = f"{type(self).__name__}:{name}" if isinstance(name, str) else type(self).__name__
        saved = _active.call(
            "model", label, {"messages": messages, "stop": stop, "options": extra}, run
        )
        return LLMResult(
            generations=[
                [ChatGeneration(message=g["message"], generation_info=g["info"]) for g in group]
                for group in saved["generations"]
            ],
            llm_output=saved["llm_output"],
        )

    return generate


def _unsupported(what: str) -> Callable[[Any], Any]:
    def make(original: Any) -> Any:
        @functools.wraps(original)
        def refuse(*args: Any, **kwargs: Any) -> Any:
            raise UnsupportedGraphError(
                f"The agent used {what}. Only synchronous chat model invoke() calls and "
                "synchronous tools are supported in this version"
            )

        return refuse

    return make
