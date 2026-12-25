"""Saves runs under ``.nodeproof/runs/<id>/``. Everything is redacted before it is written."""

from __future__ import annotations

import re
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, TypeVar

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, ValidationError

from nodeproof.capture.redact import Redactor
from nodeproof.errors import NodeproofError, UnreplayableValueError
from nodeproof.models import RunTrace
from nodeproof.serialize import decode, encode

TRACE, CHECKPOINTS = "trace.json", "checkpoints.sqlite"
LABEL, JUDGEMENT = "label.json", "judgement.json"
DIAGNOSIS = "diagnosis.json"
GENERATED, VERIFICATION = "generated.json", "verification.json"
M = TypeVar("M", bound=BaseModel)
_RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")


class RunStore:
    def __init__(self, root: Path) -> None:
        self.runs = root / ".nodeproof" / "runs"

    def folder(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            raise NodeproofError(f"{run_id!r} is not a run id")
        return self.runs / run_id

    def save(self, trace: RunTrace, saver: BaseCheckpointSaver[Any], redactor: Redactor) -> Path:
        target = self.folder(trace.run_id)
        self.runs.mkdir(parents=True, exist_ok=True)
        # Build in a temporary folder, so a failure never leaves half a run behind.
        with tempfile.TemporaryDirectory(dir=self.runs, prefix="tmp-") as name:
            work = Path(name) / "run"
            work.mkdir()
            with closing(sqlite3.connect(work / CHECKPOINTS, check_same_thread=False)) as conn:
                _copy_checkpoints(saver, SqliteSaver(conn), redactor)
            trace.redactions = dict(sorted(redactor.counts.items()))
            text = trace.model_dump_json(indent=2)
            (work / TRACE).write_text(text + "\n", encoding="utf-8", newline="\n")
            work.rename(target)
        return target

    def load(self, run_id: str) -> RunTrace:
        path = self.folder(run_id) / TRACE
        if not path.is_file():
            raise NodeproofError(f"No run {run_id} in {self.runs}")
        try:
            return RunTrace.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as error:
            raise NodeproofError(f"{path} is not a trace this version can read") from error

    def write_note(self, run_id: str, name: str, note: BaseModel) -> None:
        """Save a label or judgement next to the trace."""
        path = self.folder(run_id) / name
        path.write_text(note.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")

    def remove_note(self, run_id: str, name: str) -> None:
        (self.folder(run_id) / name).unlink(missing_ok=True)

    def read_note(self, run_id: str, name: str, kind: type[M]) -> M | None:
        path = self.folder(run_id) / name
        if not path.is_file():
            return None
        try:
            return kind.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError as error:
            raise NodeproofError(f"{path} is not valid") from error

    @contextmanager
    def checkpoints(self, run_id: str, until: str | None = None) -> Iterator[SqliteSaver]:
        """Open an in-memory copy, so forks never change the saved evidence.

        With ``until``, the copy ends at that checkpoint, before any of its nodes ran. Saved
        results of those nodes are dropped, or LangGraph would use them instead of rerunning.
        """
        path = self.folder(run_id) / CHECKPOINTS
        if not path.is_file():
            raise NodeproofError(f"No checkpoints for run {run_id}")
        with (
            closing(sqlite3.connect(path)) as saved,
            closing(sqlite3.connect(":memory:", check_same_thread=False)) as copy,
        ):
            saved.backup(copy)
            if until is not None:
                copy.execute("DELETE FROM checkpoints WHERE checkpoint_id > ?", (until,))
                copy.execute("DELETE FROM writes")
                copy.commit()
            # Strict: a checkpoint file may not name arbitrary classes to load.
            yield SqliteSaver(copy, serde=JsonPlusSerializer(allowed_msgpack_modules=None))


def _copy_checkpoints(
    source: BaseCheckpointSaver[Any], target: SqliteSaver, redactor: Redactor
) -> None:
    def clean(value: Any) -> Any:
        try:
            return decode(redactor(encode(value)))
        except UnreplayableValueError as error:
            raise UnreplayableValueError(f"Cannot save the graph state: {error}") from error

    for item in reversed(list(source.list(None))):
        conf = item.config["configurable"]
        parent = item.parent_config["configurable"]["checkpoint_id"] if item.parent_config else None
        checkpoint = item.checkpoint.copy()
        checkpoint["channel_values"] = {
            k: clean({k: v})[k] for k, v in checkpoint["channel_values"].items()
        }
        saved = target.put(
            {
                "configurable": {
                    "thread_id": conf["thread_id"],
                    "checkpoint_ns": conf["checkpoint_ns"],
                    "checkpoint_id": parent,
                }
            },
            checkpoint,
            item.metadata,
            {},
        )
        by_task: dict[str, list[tuple[str, Any]]] = {}
        for task_id, channel, value in item.pending_writes or []:
            by_task.setdefault(task_id, []).append((channel, clean({channel: value})[channel]))
        for task_id, writes in by_task.items():
            target.put_writes(saved, writes, task_id)
