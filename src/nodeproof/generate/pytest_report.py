"""A pytest plugin that only ``nodeproof verify`` loads, with ``-p``.

It writes down exactly how a test ended, and can point the test at other source code or give
the node a corrected output. Ordinary pytest runs never load it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from nodeproof import testing
from nodeproof.models import Correction
from nodeproof.serialize import class_name

REPORT, ROOT, CORRECTION = "NODEPROOF_REPORT", "NODEPROOF_ROOT", "NODEPROOF_CORRECTION"
_results: list[dict[str, Any]] = []


def pytest_configure() -> None:
    if root := os.environ.get(ROOT):
        testing.overrides.root = Path(root)
    if correction := os.environ.get(CORRECTION):
        text = Path(correction).read_text(encoding="utf-8")
        testing.overrides.correction = Correction.model_validate_json(text)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.when == "call" or report.outcome != "passed":
        error = call.excinfo
        _results.append(
            {
                "when": report.when,
                "outcome": report.outcome,
                "xfail": hasattr(report, "wasxfail"),
                "exception": class_name(error.type) if error else None,
                "message": str(error.value)[:1000] if error else None,
            }
        )
    return report


def pytest_sessionfinish() -> None:
    reports = [asdict(r) for r in testing.overrides.live_reports]
    stopped = testing.overrides.stopped_early
    data = {"tests": _results, "live": reports, "stopped_early": stopped}
    Path(os.environ[REPORT]).write_text(json.dumps(data), encoding="utf-8")
