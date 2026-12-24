"""Command line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from nodeproof import __version__
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import JUDGEMENT, LABEL, RunStore
from nodeproof.config import FILE_NAME, gemini_api_key, load_config, load_factory
from nodeproof.demo.cases import Case, case_ids, load_case, policy, write_agent
from nodeproof.demo.runner import differences, run_case
from nodeproof.errors import NodeproofError
from nodeproof.llm.base import CallBudget
from nodeproof.llm.gemini import GeminiClient
from nodeproof.models import RunRecord
from nodeproof.replay.engine import replay_run
from nodeproof.signals.judge import judge_run
from nodeproof.signals.labels import (
    FailureSignal,
    HumanLabel,
    Judgement,
    collect_signals,
    make_label,
)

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
def capture(
    input_file: Annotated[Path, typer.Option("--input", help="JSON file with the graph input.")],
    graph: Annotated[
        str | None, typer.Argument(help="module:function that returns an uncompiled StateGraph.")
    ] = None,
    resume: Annotated[
        list[Path] | None,
        typer.Option(help="JSON file with the answer to an interrupt. Repeat for more."),
    ] = None,
) -> None:
    """Run the graph for real, with its real models and tools, and save a redacted recording."""
    root = Path.cwd()
    try:
        config = load_config(root)
        entrypoint = graph or config.graph
        if entrypoint is None:
            raise NodeproofError("Name the graph as module:function, or set it in nodeproof.toml")
        trace = capture_run(
            load_factory(entrypoint, root),
            _read_json(input_file),
            resumes=[_read_json(p) for p in resume or []],
            entrypoint=entrypoint,
            store=RunStore(root),
            new_redactor=config.new_redactor,
            root=root,
        )
    except NodeproofError as error:
        _stop(error)
    typer.echo(f"Saved run {trace.run_id}")
    _print_record(trace.record)
    found = ", ".join(f"{n} {kind.lower()}" for kind, n in trace.redactions.items())
    typer.echo(f"  redacted: {found or 'nothing found'} (best effort, check before sharing)")
    if trace.replay_problems:
        typer.echo("  replay:   does NOT match, so this run cannot be used for a test:")
        for problem in trace.replay_problems:
            typer.echo(f"            - {problem}")
        raise typer.Exit(1)
    typer.echo("  replay:   matches the recording, offline")


@app.command()
def verify(
    run_id: Annotated[str, typer.Argument(help="The run to replay.")],
    allow_tool: Annotated[
        list[str] | None,
        typer.Option(help="Run this tool for real instead of using its recording. Repeatable."),
    ] = None,
) -> None:
    """Replay a saved run offline and check that the outcome is the same."""
    root = Path.cwd()
    try:
        trace = RunStore(root).load(run_id)
        factory = load_factory(trace.entrypoint, root)
        result = replay_run(
            trace,
            factory,
            allow_tools=frozenset(allow_tool or []),
            root=root,
            new_redactor=load_config(root).new_redactor,
        )
    except NodeproofError as error:
        _stop(error)
    _print_record(result.record)
    live = sum(c.origin == "live" for c in result.record.calls)
    typer.echo(f"  calls:    {len(result.record.calls) - live} from the recording, {live} real")
    for difference in result.differences:
        typer.echo(f"  - {difference}")
    typer.echo("Outcome differs" if result.differences else "Same outcome as the recording")
    if result.differences:
        raise typer.Exit(1)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise NodeproofError(f"Cannot read {path} as JSON: {error}") from error


def _stop(error: NodeproofError) -> NoReturn:
    typer.echo(f"{type(error).__name__}: {error}", err=True)
    raise typer.Exit(2) from error


def _print_record(record: RunRecord) -> None:
    typer.echo(f"  outcome:  {record.status}")
    typer.echo(f"  path:     {' -> '.join(e.node for e in record.executions)}")
    if record.error:
        typer.echo(
            f"  error:    {_safe(record.error.type.split(':')[-1])}: {_safe(record.error.message)}"
        )


@app.command()
def mark(
    run_id: Annotated[str, typer.Argument(help="The run to label.")],
    note: Annotated[
        str | None, typer.Option(help="What should have happened. Needed to mark a failure.")
    ] = None,
    ok: Annotated[bool, typer.Option("--ok", help="Mark the run as correct.")] = False,
    replace: Annotated[bool, typer.Option("--replace", help="Replace an earlier label.")] = False,
) -> None:
    """Record your own verdict on a run. This also confirms or overrules the judge."""
    root = Path.cwd()
    store = RunStore(root)
    try:
        trace = store.load(run_id)
        if store.read_note(run_id, LABEL, HumanLabel) and not replace:
            raise NodeproofError("This run already has a label. Use --replace to change it")
        label = make_label(ok=ok, note=note, redactor=load_config(root).new_redactor())
        store.write_note(run_id, LABEL, label)
        judgement = store.read_note(run_id, JUDGEMENT, Judgement)
    except NodeproofError as error:
        _stop(error)
    typer.echo(f"Marked {run_id} as {label.verdict}")
    _print_signals(collect_signals(trace, label, judgement))


@app.command()
def judge(run_id: Annotated[str, typer.Argument(help="The run to judge.")]) -> None:
    """Ask Gemini whether a run went wrong. Its answer is a suggestion until you confirm it."""
    root = Path.cwd()
    store = RunStore(root)
    try:
        trace = store.load(run_id)
        config = load_config(root)
        client = GeminiClient(gemini_api_key(root), config.model, budget=CallBudget(5))
        typer.echo(
            f"Sending the redacted trace to {config.model}. "
            "On Gemini's free tier, Google may use it to improve its products.",
            err=True,
        )
        judgement = judge_run(trace, client, config.description)
        store.write_note(run_id, JUDGEMENT, judgement)
        label = store.read_note(run_id, LABEL, HumanLabel)
    except NodeproofError as error:
        _stop(error)
    typer.echo(f"Suggestion: {judgement.verdict} ({judgement.model})")
    typer.echo(f"  reason:   {_safe(judgement.reason)}")
    for item in judgement.evidence:
        typer.echo(f"  evidence: {_safe(item.quote)}")
    if judgement.problem:
        typer.echo(f"  rejected: {_safe(judgement.problem)}")
    if not config.description:
        typer.echo("  tip:      add a description of the agent to nodeproof.toml")
    _print_signals(collect_signals(trace, label, judgement))
    if label is None:
        typer.echo(
            'To confirm a failure:  nodeproof mark RUN_ID --note "what should have happened"'
        )
        typer.echo("To mark it correct:    nodeproof mark RUN_ID --ok")


def _print_signals(signals: list[FailureSignal]) -> None:
    if not signals:
        typer.echo("  signals:  none")
    for signal in signals:
        state = "confirmed" if signal.confirmed else "not confirmed"
        where = f" in {signal.node}" if signal.node else ""
        typer.echo(f"  signal:   {signal.source}{where} ({state}): {_safe(signal.summary)}")


def _safe(text: str) -> str:
    """Trace text can hold terminal control codes, so drop anything that is not printable."""
    return "".join(c if c.isprintable() else " " for c in text)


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
        scenario = cases[0].scenario
        _write_json(export / "input.json", scenario.input)
        if scenario.approval is not None:
            _write_json(export / "resume.json", scenario.approval)
        settings = f'graph = "refund_agent.graph:build_graph"\ndescription = """\n{policy()}"""\n'
        (export / FILE_NAME).write_text(settings, encoding="utf-8")
        typer.echo(f"Wrote {package} and its input")
        return

    failed = sum(
        not _run_and_print(case, fixed=fixed, detail=case_id is not None) for case in cases
    )
    typer.echo(f"{len(cases) - failed} correct, {failed} wrong (scripted model, offline)")
    if failed:
        raise typer.Exit(1)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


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
