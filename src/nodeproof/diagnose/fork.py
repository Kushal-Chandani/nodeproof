"""Continues a saved run from just before one node, with or without a correction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from nodeproof.capture.redact import Redactor
from nodeproof.capture.store import RunStore
from nodeproof.diagnose.rank import Step
from nodeproof.errors import NodeproofError, UnrecordedCallError
from nodeproof.generate.expectation import Expectation, verdict
from nodeproof.llm.base import CallBudget
from nodeproof.models import Correction, RunRecord, RunTrace
from nodeproof.replay.engine import ReplaySession, drive
from nodeproof.serialize import decode
from nodeproof.session import Driver, GraphFactory
from nodeproof.signals.judge import render_error


class Trial(BaseModel):
    """The same fork, run one or more times."""

    runs: int = 0
    passed: int = 0
    undecided: int = 0
    problem: str | None = None
    """Why a run could not be decided."""
    live_model: bool = False
    crash: str | None = None
    """The exception that ended the last run, if any."""


@dataclass
class Lab:
    """Everything a fork needs, and what it is allowed to do."""

    trace: RunTrace
    factory: GraphFactory
    root: Path
    store: RunStore
    expectation: Expectation
    budget: CallBudget
    allow_tools: frozenset[str] = frozenset()
    live_models: bool = False
    extra_resumes: list[Any] = field(default_factory=list)
    """Answers for pauses that the recorded run never reached."""
    repeats: int = 3
    show_code: bool = False
    """Send the source of each suspect to the model that corrects it."""
    new_redactor: Callable[[], Redactor] = Redactor

    def run(self, step: Step, correction: Correction | None, *, fresh: bool = False) -> Trial:
        """Repeat only if a real model was involved. Otherwise every run is the same.

        ``fresh`` asks the models of later nodes again, instead of using their recorded answers.
        A control needs that, or it could never show that the failure was only bad luck.
        """
        trial = Trial()
        while trial.runs < (self.repeats if trial.live_model else 1):
            trial.runs += 1
            try:
                record, problem = self._once(step, correction, fresh)
            except NodeproofError as error:
                trial.undecided += 1
                trial.problem = str(error)
                break
            trial.live_model |= any(c.kind == "model" and c.origin == "live" for c in record.calls)
            trial.crash = _describe_crash(record)
            # A crashed run is never right, even if an early step already wrote the right value.
            result = False if record.error else verdict(self.expectation, record)
            if result is None:
                trial.undecided += 1
                trial.problem = problem or "The run ended too early to decide"
                break
            trial.passed += result
        return trial

    def _once(
        self, step: Step, correction: Correction | None, fresh: bool
    ) -> tuple[RunRecord, str | None]:
        recorded = self.trace.record
        before = [e for e in recorded.executions if e.step < step.number]
        done = {e.task_id for e in before}
        checkpoint = step.attempts[0].checkpoint_id
        if checkpoint is None:
            raise NodeproofError(f"There is no checkpoint before node {step.node!r}")
        session = ReplaySession(
            [c for c in recorded.calls if c.task_id not in done],
            allow_tools=self.allow_tools,
            live_models=self.live_models,
            prefer_recorded=True,
            fresh_models_except=step.node if fresh else None,
            budget=self.budget,
            new_redactor=self.new_redactor,
        )
        answers = recorded.resumes[sum(e.status == "interrupted" for e in before) :]
        if correction is not None and correction.replaces_node:
            # The node will not pause, so nobody may use up the answers meant for it.
            start = step.answers_before - sum(e.status == "interrupted" for e in before)
            answers = answers[:start] + answers[start + len(step.answers) :]
        with self.store.checkpoints(self.trace.run_id, until=checkpoint) as saver:
            driver = Driver(
                self.factory, session, saver, self.root, correction=correction, partial=True
            )
            record = drive(driver, None, [*decode(answers), *self.extra_resumes])
        broken = next(
            (c for c in record.calls if c.origin == "live" and c.kind == "model" and c.error), None
        )
        if broken and broken.error:
            raise NodeproofError(f"A live model call failed: {broken.error.message}")
        record.executions = before + record.executions
        record.calls = [c for c in recorded.calls if c.task_id in done] + record.calls
        return record, self._why_undecided(record, session)

    def _why_undecided(self, record: RunRecord, session: ReplaySession) -> str | None:
        if record.status == "paused":
            return "It paused for a person. Give the answer with --resume"
        if not isinstance(session.failure, UnrecordedCallError):
            return str(session.failure) if session.failure else None
        call = next(c for c in reversed(record.calls) if c.response is None and c.error is None)
        if call.kind == "model":
            return "It needs a new answer from the agent's model. Allow that with --live-model"
        return (
            f"It needs tool {call.name!r}, called in a new way. "
            f"If that is safe to run for real, use --allow-tool {call.name}"
        )


def _describe_crash(record: RunRecord) -> str | None:
    """Every crash in the last step, in a fixed order. Parallel nodes can fail in any order."""
    if record.error is None:
        return None
    last = max((e.step for e in record.executions), default=None)
    crashes = sorted(
        f"{render_error(e.error)} in {e.node!r}"
        for e in record.executions
        if e.step == last and e.error
    )
    return ", and ".join(crashes) or render_error(record.error)
