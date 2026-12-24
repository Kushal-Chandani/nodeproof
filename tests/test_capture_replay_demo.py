"""All ten failures must replay offline with the same outcome, without real tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import RunStore
from nodeproof.demo.cases import case_ids, load_case
from nodeproof.demo.runner import run_case
from nodeproof.demo.scripted_model import ScriptedModel
from nodeproof.errors import NodeproofError
from nodeproof.replay.engine import replay_run
from nodeproof.session import CONFIG
from tests.helpers import demo_factory, resumes


@pytest.mark.parametrize("fixed", [False, True], ids=["faulty", "fixed"])
@pytest.mark.parametrize("case_id", case_ids())
def test_replays_with_the_same_outcome(
    case_id: str, fixed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = load_case(case_id)
    independent = run_case(case, fixed=fixed)
    factory, backend = demo_factory(case, tmp_path, fixed=fixed)
    store = RunStore(tmp_path)
    answers = resumes(case) if independent.outcome.approvals_requested else []
    saved = capture_run(
        factory, case.scenario.input, resumes=answers, entrypoint="x:y", store=store, root=tmp_path
    )
    assert saved.replay_problems == []
    trace = store.load(saved.run_id)

    # The recording agrees with a run that nodeproof had no part in.
    assert [e.node for e in trace.record.executions if e.status == "ok"] == independent.path
    assert trace.record.final_state.get("resolution") == independent.outcome.resolution
    assert (trace.record.error is None) == (independent.outcome.error is None)
    if trace.record.error:
        assert trace.record.error.type == f"builtins:{independent.outcome.error}"

    # From here on, any real model or tool body is a test failure.
    def tripwire(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("A real model or tool ran during replay")

    monkeypatch.setattr(ScriptedModel, "_generate", tripwire)
    monkeypatch.setattr("langchain_core.tools.StructuredTool._run", tripwire)
    backend.refunds.clear()
    backend.replies.clear()
    result = replay_run(trace, factory, root=tmp_path)

    assert result.differences == []
    assert result.record.status == trace.record.status
    assert result.record.calls
    assert {c.origin for c in result.record.calls} == {"replayed"}
    assert backend.refunds == []
    assert backend.replies == []


def test_the_tripwire_itself_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Allowing a tool does run its real body, so the test above can fail."""
    case = load_case("c02")
    factory, backend = demo_factory(case, tmp_path)
    trace = capture_run(
        factory, case.scenario.input, entrypoint="x:y", store=RunStore(tmp_path), root=tmp_path
    )
    backend.refunds.clear()
    result = replay_run(trace, factory, allow_tools=frozenset({"issue_refund"}), root=tmp_path)
    assert len(backend.refunds) == 1
    assert [c.name for c in result.record.calls if c.origin == "live"] == ["issue_refund"]


def test_changed_code_with_new_arguments_stops_replay(tmp_path: Path) -> None:
    case = load_case("c02")
    faulty, _ = demo_factory(case, tmp_path / "a")
    fixed, backend = demo_factory(case, tmp_path / "b", fixed=True)
    trace = capture_run(
        faulty, case.scenario.input, entrypoint="x:y", store=RunStore(tmp_path), root=tmp_path
    )
    with pytest.raises(NodeproofError, match="No recording for tool 'issue_refund'"):
        replay_run(trace, fixed, root=tmp_path)
    assert backend.refunds == []


def test_saved_checkpoints_can_be_resumed(tmp_path: Path) -> None:
    """Later phases fork from these, so check that a copied checkpoint continues correctly."""
    case = load_case("c05")
    factory, _ = demo_factory(case, tmp_path)
    store = RunStore(tmp_path)
    trace = capture_run(
        factory,
        case.scenario.input,
        resumes=resumes(case),
        entrypoint="x:y",
        store=store,
        root=tmp_path,
    )
    assert all(e.checkpoint_id for e in trace.record.executions)
    refund_step = next(e for e in trace.record.executions if e.node == "issue_refund")
    before = store.checkpoints(trace.run_id)
    file = store.folder(trace.run_id) / "checkpoints.sqlite"
    original = file.read_bytes()
    with before as saver:
        graph = factory().compile(checkpointer=saver)
        thread = CONFIG["configurable"]["thread_id"]
        at = {"configurable": {"thread_id": thread, "checkpoint_id": refund_step.checkpoint_id}}
        assert graph.get_state(at).next == ("issue_refund",)
        assert graph.invoke(None, at)["resolution"] == "refunded"
    assert file.read_bytes() == original
