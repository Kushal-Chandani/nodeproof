"""Failure signals: exceptions, human labels, and suggestions from the judge."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from nodeproof.capture.redact import Redactor, without_numbers
from nodeproof.errors import NodeproofError
from nodeproof.models import RunTrace

MIN_NOTE = 10


class _Saved(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HumanLabel(_Saved):
    verdict: Literal["failure", "ok"]
    should_have_happened: str | None
    created_at: str


class Evidence(_Saved):
    quote: str


class Judgement(_Saved):
    """The judge's opinion. It never counts as a confirmed failure."""

    verdict: Literal["failure", "ok", "unsure", "unusable"]
    reason: str
    evidence: list[Evidence]
    problem: str | None = None
    model: str
    used_description: bool
    input_tokens: int
    output_tokens: int
    created_at: str


class FailureSignal(_Saved):
    source: Literal["exception", "human", "judge"]
    confirmed: bool
    node: str | None
    summary: str


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def make_label(*, ok: bool, note: str | None, redactor: Redactor) -> HumanLabel:
    note = " ".join((note or "").split())
    if ok:
        if note:
            raise NodeproofError("A run marked ok takes no note")
        return HumanLabel(verdict="ok", should_have_happened=None, created_at=now())
    if len(note) < MIN_NOTE:
        raise NodeproofError("Say what should have happened, in a few words, with --note")
    # Unnumbered, because numbers here would not line up with the ones in the trace.
    text = without_numbers(redactor.text(note))
    return HumanLabel(verdict="failure", should_have_happened=text, created_at=now())


def exception_signal(trace: RunTrace) -> FailureSignal | None:
    error = trace.record.error
    if error is None:
        return None
    # The last failed node. A retried node may have failed earlier and then recovered.
    failed = [e.node for e in trace.record.executions if e.status == "error"]
    kind = error.type.split(":")[-1]
    return FailureSignal(
        source="exception",
        confirmed=True,
        node=failed[-1] if failed else None,
        summary=f"{kind}: {error.message}",
    )


def collect_signals(
    trace: RunTrace, label: HumanLabel | None, judgement: Judgement | None
) -> list[FailureSignal]:
    """All failure signals. A person who marks a run ok overrides the others."""
    if label is not None and label.verdict == "ok":
        return []
    signals = [s for s in [exception_signal(trace)] if s is not None]
    if label is not None:
        note = label.should_have_happened or ""
        signals.append(FailureSignal(source="human", confirmed=True, node=None, summary=note))
    if judgement is not None and judgement.verdict == "failure":
        signals.append(
            FailureSignal(source="judge", confirmed=False, node=None, summary=judgement.reason)
        )
    return signals
