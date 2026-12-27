from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from nodeproof.cli import app
from tests.helpers import forget

runner = CliRunner()


def test_demo_reports_failures_and_exit_code() -> None:
    result = runner.invoke(app, ["demo", "--all"])
    assert result.exit_code == 1
    assert "0 correct, 10 wrong" in result.output


def test_fixed_demo_passes() -> None:
    result = runner.invoke(app, ["demo", "--fixed"])
    assert result.exit_code == 0
    assert "10 correct, 0 wrong" in result.output


def test_the_demo_runs_the_whole_pipeline_offline() -> None:
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 0, result.output
    assert "the model blamed: lookup_order" in result.output
    assert "Node at fault, by experiment: lookup_order" in result.output
    assert "\nVerified\n" in result.output
    assert "Evidence: fixed code" in result.output


def test_unknown_case_is_a_usage_error() -> None:
    assert runner.invoke(app, ["demo", "nope"]).exit_code == 2


def test_export_refuses_to_overwrite(tmp_path: Path) -> None:
    args = ["demo", "c01", "--export", str(tmp_path)]
    assert runner.invoke(app, args).exit_code == 0
    assert (tmp_path / "refund_agent" / "nodes.py").exists()
    assert runner.invoke(app, args).exit_code == 2


def test_capture_then_verify_from_an_exported_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner.invoke(app, ["demo", "c08", "--export", str(tmp_path)]).exit_code == 0
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    forget("refund_agent")
    try:
        args = ["capture", "refund_agent.graph:build_graph"]
        args += ["--input", "input.json", "--resume", "resume.json"]
        captured = runner.invoke(app, args)
        assert captured.exit_code == 0, captured.output
        assert "matches the recording, offline" in captured.output
        run_id = next((tmp_path / ".nodeproof" / "runs").iterdir()).name
        verified = runner.invoke(app, ["verify", run_id])
        assert verified.exit_code == 0, verified.output
        assert "0 real" in verified.output
    finally:
        forget("refund_agent")


@pytest.mark.parametrize("run_id", ["../../etc", "20260101-000000-abcdef"])
def test_verify_rejects_unknown_runs(
    run_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["verify", run_id]).exit_code == 2
