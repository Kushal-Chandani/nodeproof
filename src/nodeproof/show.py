"""Prints results. Text from a trace is cleaned before it reaches the terminal."""

from __future__ import annotations

import typer

from nodeproof.diagnose.fork import Trial
from nodeproof.diagnose.verdict import SuspectResult
from nodeproof.generate.verify import Outcome, Verification
from nodeproof.models import RunRecord


def safe(text: str) -> str:
    """Trace text can hold terminal control codes, so drop anything that is not printable."""
    return "".join(c if c.isprintable() else " " for c in text)


def record(run: RunRecord) -> None:
    typer.echo(f"  outcome:  {run.status}")
    typer.echo(f"  path:     {' -> '.join(e.node for e in run.executions)}")
    if run.error:
        typer.echo(f"  error:    {safe(run.error.type.split(':')[-1])}: {safe(run.error.message)}")


def suspect(result: SuspectResult) -> None:
    def show(trial: Trial | None) -> str:
        return f"{trial.passed} of {trial.runs}" if trial else "-"

    typer.echo(f"  {result.node}: {result.status.replace('_', ' ')}")
    if result.control:
        typer.echo(
            f"      came out right: {show(result.corrected)} with the correction, "
            f"{show(result.control)} without"
        )
    if result.detail:
        typer.echo(f"      {safe(result.detail)}")


def verification(result: Verification) -> None:
    def show(outcome: Outcome) -> str:
        if outcome.live:
            return str(outcome.live)
        kind = (outcome.exception or "").split(":")[-1]
        return f"{outcome.result} ({kind})" if kind else outcome.result

    typer.echo(f"  current code: {show(result.before)}")
    if result.after and result.evidence == "fixed_code":
        typer.echo(f"  fixed code:   {show(result.after)}  [from {result.fixed_source}]")
    elif result.after:
        typer.echo(f"  corrected:    {show(result.after)}  [weaker evidence: the node was given")
        typer.echo("                the right answer. This does not test a fix]")
    if result.live:
        typer.echo("  Live runs estimate a failure rate. They do not prove a fix.")
    typer.echo("Verified" if result.verified else f"NOT verified: {safe(result.problem or '')}")
