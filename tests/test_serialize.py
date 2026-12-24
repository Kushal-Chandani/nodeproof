from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel

from nodeproof.errors import UnreplayableValueError
from nodeproof.serialize import decode, encode


class Colour(Enum):
    RED = 1


class Item(BaseModel):
    name: str
    when: date


@dataclass(frozen=True)
class Pair:
    left: int
    right: tuple[int, ...]


@pytest.mark.parametrize(
    "value",
    [
        None,
        [1, 2.5, "x", True],
        {"a": {"b": [None]}},
        {1: "int key"},
        {"$type": "looks like a tag", "value": 1},
        (1, (2, 3)),
        {1, 2},
        datetime(2026, 1, 2, tzinfo=UTC),
        date(2026, 1, 2),
        Decimal("1.10"),
        UUID(int=5),
        b"\x00\xff",
        Colour.RED,
        Item(name="a", when=date(2026, 1, 2)),
        Pair(1, (2, 3)),
        [HumanMessage("hi", id="1"), ToolMessage("ok", tool_call_id="c")],
        AIMessage("x", tool_calls=[{"name": "f", "args": {"a": 1}, "id": "c"}]),
        Command(update={"a": (1, 2)}, goto="next"),
    ],
    ids=lambda v: type(v).__name__,
)
def test_round_trip_through_json(value: Any) -> None:
    result = decode(json.loads(json.dumps(encode(value))))
    assert result == value
    assert type(result) is type(value)


def test_exception_round_trip() -> None:
    error = decode(json.loads(json.dumps(encode(KeyError("currency")))))
    assert type(error) is KeyError
    assert error.args == ("currency",)


def test_unknown_objects_are_kept_as_text_and_refuse_to_decode() -> None:
    saved = encode(object())
    assert saved["value"] == "<object object>"
    with pytest.raises(UnreplayableValueError):
        decode(saved)


@pytest.mark.parametrize("name", ["os:system", "antigravity:x", "builtins:eval", "builtins:int"])
def test_trace_cannot_name_arbitrary_classes(name: str) -> None:
    with pytest.raises(UnreplayableValueError):
        decode({"$type": "exception", "class": name, "value": ["x"]})
