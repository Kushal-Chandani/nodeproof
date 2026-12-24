"""Secrets must not reach the disk, and redaction must not break replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph

import nodeproof
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.redact import Redactor
from nodeproof.capture.store import RunStore
from nodeproof.errors import UnreplayableValueError
from nodeproof.replay.engine import replay_run
from nodeproof.serialize import encode
from tests.helpers import all_bytes

# Built from parts so that secret scanners do not flag this file.
API_KEY = "AIza" + "Sy" + "D3adB33f" * 4
TOKEN = "ghp_" + "a1B2c3D4" * 5
ENV_SECRET = "plain-looking-but-secret"  # noqa: S105
SECRETS = {
    "email": "ada.lovelace@example.org",
    "name": "Ada Lovelace",
    "phone": "+44 20 7946 0958",
    "card": "4111 1111 1111 1111",
    "ssn": "078-05-1120",
    "api key": API_KEY,
    "token": TOKEN,
    "env": ENV_SECRET,
}


class State(TypedDict, total=False):
    full_name: str
    email: str
    message: str
    answer: str
    note: str


@nodeproof.record_tool
def lookup(email: str, text: str) -> dict[str, str]:
    return {"greeting": f"Dear Ada Lovelace <{email}>", "session": f"Bearer {TOKEN}"}


def greet(state: State) -> State:
    found = lookup(state["email"], f"{state['full_name']} wrote: {state['message']}")
    return {"answer": found["greeting"], "note": f"used {API_KEY} and {ENV_SECRET}"}


def fail(state: State) -> State:
    raise ValueError(f"cannot help {state['email']}, card {SECRETS['card']}")


def factory() -> Any:
    graph = StateGraph(State)
    graph.add_node("greet", greet)
    graph.add_node("fail", fail)
    graph.add_edge(START, "greet")
    graph.add_edge("greet", "fail")
    return graph


INPUT = {
    "full_name": SECRETS["name"],
    "email": SECRETS["email"],
    "message": f"Call me on {SECRETS['phone']}. Card {SECRETS['card']}, SSN {SECRETS['ssn']}.",
}


def test_no_planted_secret_in_any_written_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHOP_API_KEY", ENV_SECRET)
    store = RunStore(tmp_path)
    trace = capture_run(factory, INPUT, entrypoint="x:y", store=store, root=tmp_path)

    names = {p.name for p in store.folder(trace.run_id).iterdir()}
    assert names == {"trace.json", "checkpoints.sqlite"}
    written = all_bytes(tmp_path)
    leaked = [name for name, value in SECRETS.items() if value.encode() in written]
    assert leaked == []
    assert str(Path.home()).encode() not in written
    assert b"user1@redacted.example" in written

    # The same failure still replays, from the redacted file alone.
    assert trace.replay_problems == []
    result = replay_run(store.load(trace.run_id), factory, root=tmp_path)
    assert result.record.status == "failed"


def test_unsaveable_state_is_not_blamed_on_the_agent(tmp_path: Path) -> None:
    class Odd:
        pass

    def bad() -> Any:
        graph = StateGraph(dict)
        graph.add_node("odd", lambda s: {"x": Odd()})
        graph.add_edge(START, "odd")
        return graph

    with pytest.raises(UnreplayableValueError, match="cannot save this graph's state"):
        capture_run(bad, {}, entrypoint="x:y", store=RunStore(tmp_path), root=tmp_path)


def test_nothing_is_left_on_disk_when_saving_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(SqliteSaver, "put", full)
    with pytest.raises(OSError, match="disk full"):
        capture_run(factory, INPUT, entrypoint="x:y", store=RunStore(tmp_path), root=tmp_path)
    assert all_bytes(tmp_path) == b""


def test_same_value_gets_same_placeholder() -> None:
    redact = Redactor(env={})
    out = redact({"a": "x@y.com", "b": ["x@y.com", "z@y.com"]})
    assert out["a"] == out["b"][0] != out["b"][1]


def test_redaction_is_stable_when_repeated() -> None:
    data = encode(INPUT)
    once = Redactor(env={})(data)
    assert Redactor(env={})(once) == once


@pytest.mark.parametrize(
    "text",
    [
        "ORD-1001",
        "2026-03-10",
        "2026-12-25T10:11:12.123456+00:00",
        "T-003",
        "1f0c5e52-7f1b-6c2e-8001-0123456789ab",
        "total_tokens",
        "1234567890123456",  # sixteen digits, but not a valid card number
        "The answer is 42.",
    ],
)
def test_ordinary_text_is_left_alone(text: str) -> None:
    assert Redactor(env={}).text(text) == text


def test_custom_rules() -> None:
    redact = Redactor(fields=["loyalty_id"], patterns=[r"EMP-\d+"], env={})
    out = redact({"loyaltyId": "gold-77", "text": "EMP-123 has gold-77"})
    assert "gold-77" not in str(out)
    assert "EMP-123" not in str(out)
