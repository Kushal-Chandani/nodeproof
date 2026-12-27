"""Saved data. Values from the agent are stored in the encoding of ``serialize.py``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CallKind = Literal["model", "tool"]
RunStatus = Literal["completed", "failed", "paused", "stopped"]
"""``stopped`` means replay reached a call that had no recorded answer."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Frame(_Model):
    file: str
    line: int
    function: str


class ErrorInfo(_Model):
    type: str
    message: str
    value: Any = None
    frames: list[Frame] = Field(default_factory=list)


class NodeExecution(_Model):
    """One attempt at running a node. A node that pauses and resumes has two."""

    node: str
    step: int
    task_id: str
    checkpoint_id: str | None = None
    status: Literal["ok", "error", "interrupted"] = "ok"
    input: Any = None
    output: Any = None
    route: list[str] | None = None
    error: ErrorInfo | None = None


class BoundaryCall(_Model):
    """One model or tool call made by the agent."""

    node: str | None
    task_id: str | None = None
    kind: CallKind
    name: str
    nested: bool = False
    args: Any = None
    response: Any = None
    error: ErrorInfo | None = None
    origin: Literal["recorded", "replayed", "live", "human"] = "recorded"


class Correction(_Model):
    """What one node should have done, applied to its first run after a fork.

    ``output`` replaces the node's state update, and the node itself does not run. Without it,
    the real node runs, with ``route`` or ``tool_args`` changed. With both ``tool_args`` and
    ``output``, the real node runs, and ``output`` then replaces only the fields it names.
    """

    node: str
    output: dict[str, Any] | None = None
    route: list[str] | None = None
    tool_args: dict[str, dict[str, Any]] = Field(default_factory=dict)
    source: Literal["model", "human"]
    reason: str = ""

    @property
    def replaces_node(self) -> bool:
        return self.output is not None and not self.tool_args


class CodeVersion(_Model):
    commit: str | None
    dirty: bool | None


class RunRecord(_Model):
    """What happened in one run, whether live or replayed."""

    status: RunStatus
    input: Any
    resumes: list[Any]
    executions: list[NodeExecution]
    calls: list[BoundaryCall]
    final_state: Any
    error: ErrorInfo | None


class RunTrace(_Model):
    schema_version: Literal[1] = 1
    run_id: str
    created_at: str
    entrypoint: str
    code: CodeVersion
    versions: dict[str, str]
    record: RunRecord
    redactions: dict[str, int]
    replay_problems: list[str] | None = None
    """Result of the replay done right after capture. Empty means it matched."""
