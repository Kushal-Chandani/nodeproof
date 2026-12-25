"""Collects what is known about a generated test, for the reviewer."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from nodeproof.capture.store import DIAGNOSIS, GENERATED, LABEL, VERIFICATION, RunStore
from nodeproof.diagnose.verdict import Diagnosis
from nodeproof.errors import NodeproofError
from nodeproof.generate.expectation import describe
from nodeproof.generate.render import SavedTest, node_run, printable
from nodeproof.generate.verify import Verification
from nodeproof.signals.labels import HumanLabel


class SuspectEvidence(BaseModel):
    node: str
    status: str
    with_correction: str | None = None
    without_correction: str | None = None


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    recorded_at: str
    commit: str | None
    uncommitted_changes: bool | None
    outcome: str
    error: str | None
    should_have_happened: str | None
    node: str
    node_status: str
    node_chosen_by: Literal["experiment", "person"]
    checks: list[str]
    suspects: list[SuspectEvidence]
    diagnosis_model: str | None
    verification: Verification


class Package(BaseModel):
    """The only files a pull request may add, by path relative to the project."""

    test_name: str
    files: dict[str, str]
    evidence: Evidence
    live: bool


def collect(store: RunStore, run_id: str, root: Path, folder: Path) -> Package:
    trace = store.load(run_id)
    saved = store.read_note(run_id, GENERATED, SavedTest)
    if saved is None:
        raise NodeproofError("There is no generated test for this run. Use `nodeproof generate`")
    name = saved.test.name
    result = store.read_note(run_id, VERIFICATION, Verification)
    if result is None or result.test != name or not result.verified:
        raise NodeproofError("The test is not verified yet. Use `nodeproof verify` on it first")

    expected = {
        folder / f"{name}.py": saved.test.source,
        folder / f"{name}.json": saved.test.fixture_text(),
    }
    files = {}
    for path, text in expected.items():
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            raise NodeproofError(f"{path} is missing or was edited after it was verified")
        files[path.relative_to(root).as_posix()] = text

    node = saved.test.fixture.node
    label = store.read_note(run_id, LABEL, HumanLabel)
    diagnosis = store.read_note(run_id, DIAGNOSIS, Diagnosis)
    by_experiment = diagnosis is not None and diagnosis.nodes == [node]
    error = trace.record.error
    evidence = Evidence(
        run_id=run_id,
        recorded_at=trace.created_at,
        commit=trace.code.commit,
        uncommitted_changes=trace.code.dirty,
        outcome=trace.record.status,
        error=f"{error.type.split(':')[-1]}: {error.message}" if error else None,
        should_have_happened=label.should_have_happened if label else None,
        node=node,
        node_status=node_run(trace, node)[-1].status,
        node_chosen_by="experiment" if by_experiment else "person",
        checks=[describe(c) for c in saved.expectation.checks],
        suspects=[
            SuspectEvidence(
                node=s.node,
                status=s.status,
                with_correction=f"{s.corrected.passed} of {s.corrected.runs}"
                if s.corrected and not s.corrected.undecided
                else None,
                without_correction=f"{s.control.passed} of {s.control.runs}"
                if s.control and not s.control.undecided
                else None,
            )
            for s in (diagnosis.suspects if diagnosis else [])
        ],
        diagnosis_model=diagnosis.model if diagnosis else None,
        verification=result,
    )
    path = folder / f"{name}.evidence.json"
    files[path.relative_to(root).as_posix()] = printable(evidence.model_dump_json(indent=2)) + "\n"
    return Package(test_name=name, files=files, evidence=evidence, live=saved.test.live)
