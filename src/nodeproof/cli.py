"""Command line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nodeproof import __version__
from nodeproof.demo.cases import Case, case_ids, load_case, write_agent
from nodeproof.demo.runner import differences, run_case

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[bool, typer.Option("--version", help="Show the version.")] = False,
) -> None:
    """Turn a failed LangGraph run into a verified regression test."""
    if version:
        typer.echo(f"nodeproof {__version__}")
        raise typer.Exit


@app.command()
def demo(
    case_id: Annotated[str | None, typer.Argument(help="A case id. Omit to run all.")] = None,
    fixed: Annotated[bool, typer.Option("--fixed", help="Run the corrected agent.")] = False,
    export: Annotated[
        Path | None, typer.Option(help="Write the case's agent source here instead of running it.")
    ] = None,
) -> None:
    """Run the bundled refund agent offline, with a scripted model.

    Exits with code 1 if any run has the wrong outcome.
    """
    try:
        cases = [load_case(c) for c in ([case_id] if case_id else case_ids())]
    except KeyError as error:
        raise typer.BadParameter(str(error.args[0])) from error

    if export is not None:
        if len(cases) != 1:
            raise typer.BadParameter("--export needs one case id")
        try:
            package = write_agent(export, [] if fixed else cases[0].edits)
        except FileExistsError as error:
            raise typer.BadParameter(f"{error.filename} already exists") from error
        typer.echo(f"Wrote {package}")
        return

    failed = sum(
        not _run_and_print(case, fixed=fixed, detail=case_id is not None) for case in cases
    )
    typer.echo(f"{len(cases) - failed} correct, {failed} wrong (scripted model, offline)")
    if failed:
        raise typer.Exit(1)


def _run_and_print(case: Case, *, fixed: bool, detail: bool) -> bool:
    result = run_case(case, fixed=fixed)
    expected, actual = case.scenario.expected, result.outcome
    wrong = differences(expected, actual)
    typer.echo(f"{case.id}  {'WRONG  ' if wrong else 'correct'}  {', '.join(wrong)}".rstrip())
    if detail:
        typer.echo(f"  message:  {case.scenario.input['message']}")
        typer.echo(f"  path:     {' -> '.join(result.path)}")
        typer.echo(f"  expected: {expected.model_dump_json()}")
        typer.echo(f"  actual:   {actual.model_dump_json()}")
        if result.exception:
            typer.echo(f"  error:    {result.exception!r}")
    return not wrong
