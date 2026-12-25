"""Saves real model replies, and plays them back so results can be recomputed offline."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from nodeproof.llm.base import ModelClient, ModelError, ModelReply


class RecordedClient:
    """Answers from a file. With ``live`` set, asks the model for anything that is missing."""

    def __init__(self, path: Path, model: str, live: ModelClient | None = None) -> None:
        self._path, self._model, self._live = path, model, live
        self._lock = threading.Lock()
        self._replies: dict[str, dict[str, Any]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        )
        self.used: set[str] = set()

    @property
    def model(self) -> str:
        return self._model

    def for_repeat(self, repeat: int) -> _Repeat:
        return _Repeat(self, repeat)

    def reply(self, repeat: int, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
        request = json.dumps([self._model, system, prompt, schema, repeat], sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()
        with self._lock:
            self.used.add(key)
            if key in self._replies:
                return ModelReply(**self._replies[key])
        if self._live is None:
            raise ModelError(
                "No recorded reply for this request. A prompt, the demo, or the trace format "
                "changed, so the evaluation needs a new live run"
            )
        reply = self._live.generate(system, prompt, schema)
        with self._lock:
            self._replies[key] = vars(reply)
            self._write(self._replies)  # at once, because replies cost quota
        return reply

    def save(self) -> None:
        """Write the replies used in this run, dropping stale ones."""
        kept = {k: self._replies[k] for k in sorted(self.used) if k in self._replies}
        self._write(kept)

    def forget_live(self) -> None:
        """Drop the connection, so this object can be sent between processes."""
        self._live = None

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if k != "_lock"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state, _lock=threading.Lock())

    def merge(self, other: RecordedClient) -> None:
        with self._lock:
            self._replies |= other._replies
            self.used |= other.used
            self._write(self._replies)

    def _write(self, replies: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(exist_ok=True)
        text = json.dumps(replies, indent=1, ensure_ascii=False) + "\n"
        self._path.write_text(text, encoding="utf-8", newline="\n")


class _Repeat:
    def __init__(self, parent: RecordedClient, repeat: int) -> None:
        self._parent, self._repeat = parent, repeat

    @property
    def model(self) -> str:
        return self._parent.model

    def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
        return self._parent.reply(self._repeat, system, prompt, schema)
