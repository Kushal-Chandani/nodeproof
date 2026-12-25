"""Plays back real Gemini replies that ship with the demo."""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from typing import Any

from nodeproof.llm.base import CallBudget, ModelError, ModelReply

MODEL = "gemini-3.5-flash-lite"


def request_key(system: str, prompt: str, schema: dict[str, Any]) -> str:
    request = json.dumps([MODEL, system, prompt, schema], sort_keys=True)
    return hashlib.sha256(request.encode()).hexdigest()


class RecordedModel:
    model = MODEL

    def __init__(self, budget: CallBudget) -> None:
        path = resources.files("nodeproof.demo") / "replies.json"
        self._replies: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        self._budget = budget

    def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
        self._budget.spend()
        text = self._replies.get(request_key(system, prompt, schema))
        if text is None:
            raise ModelError("The demo has no recorded reply for this request")
        return ModelReply(text)
