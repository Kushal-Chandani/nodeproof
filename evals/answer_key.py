"""Reads the answer key. Only evaluation code and its tests may import this."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    guilty_node: str
    category: str
    surfaces_at: str
    nodes_later: int
    wrong_fields: list[str]
    error: str | None


def load_answer_key() -> dict[str, Answer]:
    path = Path(__file__).with_name("answer_key.json")
    return TypeAdapter(dict[str, Answer]).validate_json(path.read_text(encoding="utf-8"))
