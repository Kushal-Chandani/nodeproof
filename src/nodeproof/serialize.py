"""Turns agent values into plain JSON and back.

Ordinary JSON values stay as they are. Anything else becomes ``{"$type": ..., ...}``.
Decoding never imports a module, so a trace file cannot cause new code to be loaded.
"""

from __future__ import annotations

import base64
import dataclasses
import re
import sys
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, cast
from uuid import UUID

from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from langgraph.types import Command
from pydantic import BaseModel

from nodeproof.errors import UnreplayableValueError

TAG = "$type"
MAX_DEPTH = 60
_ADDRESS = re.compile(r" at 0x[0-9A-Fa-f]+")

_SCALARS: dict[str, tuple[type, Callable[[Any], str], Callable[[str], Any]]] = {
    "datetime": (datetime, datetime.isoformat, datetime.fromisoformat),
    "date": (date, date.isoformat, date.fromisoformat),
    "decimal": (Decimal, str, Decimal),
    "uuid": (UUID, str, UUID),
    "bytes": (bytes, lambda b: base64.b64encode(b).decode(), base64.b64decode),
}
_SEQUENCES: dict[str, type] = {"tuple": tuple, "set": set, "frozenset": frozenset}


def class_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def without_address(text: str) -> str:
    return _ADDRESS.sub("", text)


def encode(value: Any, _depth: int = 0) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if _depth > MAX_DEPTH:
        return _opaque(value)

    def sub(item: Any) -> Any:
        return encode(item, _depth + 1)

    cls = type(value)
    if cls is list:
        return [sub(v) for v in value]
    if isinstance(value, dict) and cls.__module__ == "builtins":
        if TAG not in value and all(type(k) is str for k in value):
            return {k: sub(v) for k, v in value.items()}
        return {TAG: "pairs", "value": [[sub(k), sub(v)] for k, v in value.items()]}
    for name, (scalar, dump, _) in _SCALARS.items():
        if cls is scalar:
            return {TAG: name, "value": dump(value)}
    for name, sequence in _SEQUENCES.items():
        if cls is sequence:
            items = [sub(v) for v in value]
            return {TAG: name, "value": items if name == "tuple" else sorted(items, key=repr)}
    if isinstance(value, BaseMessage):
        return {TAG: "message", "value": sub(message_to_dict(value))}
    if isinstance(value, BaseException):
        return {TAG: "exception", "class": class_name(cls), "value": [sub(a) for a in value.args]}
    if isinstance(value, Enum):
        return {TAG: "enum", "class": class_name(cls), "value": value.name}
    if isinstance(value, BaseModel):
        fields = {n: sub(getattr(value, n)) for n in cls.model_fields if hasattr(value, n)}
        return {TAG: "pydantic", "class": class_name(cls), "value": fields}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: sub(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {TAG: "dataclass", "class": class_name(cls), "value": fields}
    return _opaque(value)


def _opaque(value: Any) -> dict[str, Any]:
    try:
        text = repr(value)
    except Exception:
        text = "<repr failed>"
    return {TAG: "opaque", "class": class_name(type(value)), "value": without_address(text)[:500]}


def decode(data: Any) -> Any:
    if isinstance(data, list):
        return [decode(v) for v in data]
    if not isinstance(data, dict):
        return data
    if TAG not in data:
        return {k: decode(v) for k, v in data.items()}
    tag: str = data[TAG]
    value: Any = data.get("value")
    if tag == "pairs":
        return {decode(k): decode(v) for k, v in value}
    if tag in _SCALARS:
        return _SCALARS[tag][2](value)
    if tag in _SEQUENCES:
        return _SEQUENCES[tag](decode(v) for v in value)
    if tag == "message":
        return messages_from_dict([decode(value)])[0]
    if tag == "exception":
        cls = _find_class(data["class"], BaseException)
        args = tuple(decode(a) for a in value)
        error: BaseException = cls.__new__(cls, *args)
        error.args = args
        return error
    if tag == "enum":
        return _find_class(data["class"], Enum)[value]
    if tag == "pydantic":
        return _find_class(data["class"], BaseModel).model_construct(**decode(value))
    if tag == "dataclass":
        kind = _find_class(data["class"], object)
        if not dataclasses.is_dataclass(kind):
            raise UnreplayableValueError(f"{data['class']} is not a dataclass")
        item: Any = object.__new__(cast(type, kind))
        for name, field in decode(value).items():
            object.__setattr__(item, name, field)
        return item
    raise UnreplayableValueError(
        f"A value of type {data.get('class', tag)} was recorded only as text and cannot be rebuilt"
    )


def _find_class(name: str, base: type) -> Any:
    module, _, path = name.partition(":")
    found: Any = sys.modules.get(module)
    for part in path.split("."):
        found = getattr(found, part, None)
    if not isinstance(found, type) or not issubclass(found, base):
        raise UnreplayableValueError(f"Cannot find the class {name} needed to rebuild a value")
    return found


def contains_send(value: Any) -> bool:
    """True if a node or route result uses ``Send``."""
    from langgraph.types import Send

    if isinstance(value, Send):
        return True
    if isinstance(value, Command):
        return contains_send(value.goto)
    return isinstance(value, (list, tuple)) and any(contains_send(v) for v in value)
