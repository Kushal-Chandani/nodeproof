"""Checks a generated test: it must fail now, for the right reason, and pass once fixed."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from nodeproof.errors import NodeproofError
from nodeproof.generate import pytest_report
from nodeproof.generate.render import GeneratedTest
from nodeproof.models import Correction
from nodeproof.testing import LiveReport

TIMEOUT = 600


class LiveCount(BaseModel):
    runs: int
    failures: int
    crashes: dict[str, int] = {}

    def __str__(self) -> str:
        return str(LiveReport(self.runs, self.failures, self.crashes))


class Outcome(BaseModel):
    """How one pytest run of the test ended."""

    result: Literal["passed", "failed", "xfailed", "broken"]
    exception: str | None = None
    message: str | None = None
    live: LiveCount | None = None
    stopped_early: bool = False
    """The node made a call that the fixture has no answer for."""


class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test: str
    verified: bool
    problem: str | None = None
    evidence: Literal["fixed_code", "corrected_output"] | None = None
    """``corrected_output`` is weaker: the node was given the right answer, not fixed."""
    live: bool
    before: Outcome
    after: Outcome | None = None
    fixed_source: str | None = None


def verify_test(
    test: GeneratedTest,
    test_file: Path,
    root: Path,
    *,
    fixed: Path | None = None,
    fixed_source: str | None = None,
    correction: Correction | None = None,
) -> Verification:
    if test.live and fixed is not None:  # slow, and independent of each other
        with ThreadPoolExecutor(2) as pool:
            later = pool.submit(run_test, test_file, fixed, live=True)
            before, after_fix = run_test(test_file, root, live=True), later.result()
    else:
        before, after_fix = run_test(test_file, root, live=test.live), None
    result = Verification(test=test.name, verified=False, live=test.live, before=before)
    result.problem = _wrong_red(test, before)
    if result.problem:
        return result
    if not test.live:
        marked = run_test(test_file, root, ignore_xfail=False)
        if marked.result != "xfailed":
            result.problem = f"With its xfail marker the test ended as {marked.result}"
            return result

    if fixed is not None:
        result.evidence, result.fixed_source = "fixed_code", fixed_source
        result.after = after_fix or run_test(test_file, fixed)
    elif correction is not None:
        if test.live:
            result.problem = "A live test needs fixed code. Corrected output skips the model"
            return result
        result.evidence = "corrected_output"
        result.after = run_test(test_file, root, correction=correction)
    else:
        result.problem = "Not checked against a fix yet"
        return result

    after = result.after
    if test.live and after.live and before.live:
        # Both rates are reported. Passing here means fewer failures, never proof.
        result.verified = after.result == "passed" and after.live.failures < before.live.failures
    else:
        result.verified = after.result == "passed"
    if not result.verified:
        result.problem = f"The test does not pass once fixed: {after.message or after.result}"
        if "UnrecordedCall" in str(after.exception) and "for model" in str(after.message):
            result.problem += ". If the fix changed a prompt, generate the test with --live"
    return result


def _wrong_red(test: GeneratedTest, before: Outcome) -> str | None:
    """Why the failure on the current code does not count, or None if it is the right one."""
    if before.result == "passed":
        return "The test passes on the current code, so it does not show the bug"
    if before.result == "broken":
        return f"The test could not run: {before.exception}: {before.message}"
    if before.exception != test.expected_exception:
        return f"The test failed with {before.exception}, not {test.expected_exception}"
    if before.live and sum(before.live.crashes.values()) == before.live.failures:
        return f"The node only crashed, so the check was never tested. {before.live}"
    if before.stopped_early:
        return "The current code no longer matches the recording. Capture the failure again"
    return None


def run_test(
    test_file: Path,
    root: Path,
    *,
    live: bool = False,
    ignore_xfail: bool = True,
    correction: Correction | None = None,
) -> Outcome:
    """Run the test file in a new pytest process, with the graph imported from ``root``."""
    with tempfile.TemporaryDirectory(prefix="nodeproof-") as name:
        work = Path(name)
        report = work / "report.json"
        env = {
            **os.environ,
            pytest_report.REPORT: str(report),
            pytest_report.ROOT: str(root.resolve()),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        settings = work / "pytest.ini"
        settings.write_text("[pytest]\n", encoding="utf-8")
        env.pop(pytest_report.CORRECTION, None)
        env.pop("NODEPROOF_LIVE", None)
        if live:
            env["NODEPROOF_LIVE"] = "1"
        if correction is not None:
            path = work / "correction.json"
            path.write_text(correction.model_dump_json(), encoding="utf-8")
            env[pytest_report.CORRECTION] = str(path)
        folder = str(test_file.resolve().parent)
        # The project's own pytest settings and conftest could change the result, so skip them.
        command = [sys.executable, "-m", "pytest", str(test_file.resolve()), "-q", "--noconftest"]
        command += ["-p", "nodeproof.generate.pytest_report", "-p", "no:cacheprovider"]
        command += ["--import-mode=importlib", "-c", str(settings), "--rootdir", folder]
        # Without this, pytest also searches every folder above the test.
        command += ["--confcutdir", folder]
        if ignore_xfail:
            command.append("--runxfail")
        try:
            done = subprocess.run(  # noqa: S603
                command,
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise NodeproofError(f"The test did not finish in {TIMEOUT} seconds") from error
        if not report.is_file():
            return Outcome(result="broken", message=(done.stdout + done.stderr)[-1500:])
        return _outcome(json.loads(report.read_text(encoding="utf-8")), done.stdout)


def _outcome(data: dict[str, Any], output: str) -> Outcome:
    tests = data["tests"]
    if len(tests) != 1:
        return Outcome(result="broken", message=output[-1500:])
    test = tests[0]
    live = LiveCount(**data["live"][0]) if data["live"] else None
    shared: dict[str, Any] = {
        "exception": test["exception"],
        "message": test["message"],
        "live": live,
        "stopped_early": data["stopped_early"],
    }
    if test["when"] != "call":
        return Outcome(result="broken", **shared)
    if test["xfail"]:
        return Outcome(result="xfailed" if test["outcome"] == "skipped" else "failed", **shared)
    return Outcome(result="passed" if test["outcome"] == "passed" else "failed", **shared)


@contextmanager
def source_at(ref: str, root: Path) -> Iterator[Path]:
    """The project as it is at a git commit or branch, in a temporary folder."""
    if ref.startswith("-"):
        raise NodeproofError(f"{ref!r} is not a git reference")

    def git(*args: str) -> bytes:
        done = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=root,
            capture_output=True,
            check=False,
        )
        if done.returncode:
            message = done.stderr.decode(errors="replace").strip()
            raise NodeproofError(f"git {args[0]} failed: {message}")
        return done.stdout

    inside = git("rev-parse", "--show-prefix").decode().strip()
    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    archive = git("archive", "--format=tar", f"{commit}:{inside}")
    with tempfile.TemporaryDirectory(prefix="nodeproof-fixed-") as name:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(name, filter="data")
        yield Path(name)
