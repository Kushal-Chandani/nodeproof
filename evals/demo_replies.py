"""Copies the demo's Gemini replies out of the evaluation recordings.

uv run python -m evals.demo_replies
"""

from __future__ import annotations

import json
from typing import Any

from evals.diagnose_eval import FILE
from evals.generate_eval import MODEL, RECORDINGS, ROOT
from evals.recorded import RecordedClient
from nodeproof.demo.recorded_model import request_key
from nodeproof.demo.tour import tour
from nodeproof.llm.base import ModelReply

PATH = ROOT / "src" / "nodeproof" / "demo" / "replies.json"


class Collector:
    model = MODEL

    def __init__(self) -> None:
        self._inner = RecordedClient(RECORDINGS / FILE, MODEL).for_repeat(0)
        self.replies: dict[str, str] = {}

    def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
        reply = self._inner.generate(system, prompt, schema)
        self.replies[request_key(system, prompt, schema)] = reply.text
        return reply


def main() -> None:
    collector = Collector()
    tour(collector)
    text = json.dumps(collector.replies, indent=1, ensure_ascii=False) + "\n"
    PATH.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
