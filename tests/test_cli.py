from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from nodeproof.cli import app

runner = CliRunner()


def test_demo_reports_failures_and_exit_code() -> None:
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 1
    assert "0 correct, 10 wrong" in result.output


def test_fixed_demo_passes() -> None:
    result = runner.invoke(app, ["demo", "--fixed"])
    assert result.exit_code == 0
    assert "10 correct, 0 wrong" in result.output


def test_unknown_case_is_a_usage_error() -> None:
    assert runner.invoke(app, ["demo", "nope"]).exit_code == 2


def test_export_refuses_to_overwrite(tmp_path: Path) -> None:
    args = ["demo", "c01", "--export", str(tmp_path)]
    assert runner.invoke(app, args).exit_code == 0
    assert (tmp_path / "refund_agent" / "nodes.py").exists()
    assert runner.invoke(app, args).exit_code == 2
