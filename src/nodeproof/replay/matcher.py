"""Finds the recorded answer for a call made during replay."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Any

from nodeproof.capture.redact import Redactor, without_numbers
from nodeproof.models import BoundaryCall
from nodeproof.serialize import TAG


def stable(data: Any) -> Any:
    """Drop message ids, which LangChain and LangGraph may generate at random."""
    if isinstance(data, list):
        return [stable(v) for v in data]
    if not isinstance(data, dict):
        return data
    if data.get(TAG) == "message":
        value = data["value"]
        fields = {k: stable(v) for k, v in value["data"].items() if k != "id"}
        return {TAG: "message", "value": {"type": value["type"], "data": fields}}
    return {k: stable(v) for k, v in data.items()}


def as_text(data: Any) -> str:
    return json.dumps(stable(data), sort_keys=True, ensure_ascii=False)


def key(call: BoundaryCall, args: Any, *, loose: bool = False) -> str:
    text = without_numbers(as_text(args)) if loose else as_text(args)
    return json.dumps([call.node, call.kind, call.name, call.nested, text])


class Matcher:
    """Hands out each recorded call once, in order, to calls with the same key."""

    def __init__(self, recorded: list[BoundaryCall]) -> None:
        self._used: set[int] = set()
        self._exact: dict[str, deque[int]] = defaultdict(deque)
        self._loose: dict[str, deque[int]] = defaultdict(deque)
        self._recorded = recorded
        for index, call in enumerate(recorded):
            self._exact[key(call, call.args)].append(index)
            self._loose[key(call, call.args, loose=True)].append(index)

    def take(self, attempted: BoundaryCall, redactor: Redactor) -> BoundaryCall | None:
        found = self._next(self._exact[key(attempted, attempted.args)])
        if found is None:
            # The agent's own code can hold a sensitive value, such as a support address.
            # It was redacted in the recording, so compare the redacted forms.
            cleaned = redactor(attempted.args)
            if cleaned != attempted.args:
                found = self._next(self._loose[key(attempted, cleaned, loose=True)])
        return found

    def _next(self, queue: deque[int]) -> BoundaryCall | None:
        while queue:
            index = queue.popleft()
            if index not in self._used:
                self._used.add(index)
                return self._recorded[index]
        return None
