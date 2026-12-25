"""Command line interface."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from nodeproof import __version__
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import DIAGNOSIS, GENERATED, JUDGEMENT, LABEL, VERIFICATION, RunStore
from nodeproof.config import FILE_NAME, gemini_api_key, load_config, load_factory
from nodeproof.demo.cases import Case, case_ids, load_case, policy, write_agent
from nodeproof.demo.runner import differences, run_case
from nodeproof.diagnose.fork import Lab, Trial
from nodeproof.diagnose.rank import steps_of
from nodeproof.diagnose.verdict import Diagnosis, SuspectResult
from nodeproof.diagnose.verdict import diagnose as run_diagnosis
from nodeproof.errors import NodeproofError
from nodeproof.generate.derive import checks_from
from nodeproof.generate.expectation import describe
from nodeproof.generate.propose import propose, read_expectation
from nodeproof.generate.render import SavedTest, graph_nodes, make_fixture, render, write
from nodeproof.generate.verify import Outcome, Verification, run_test, source_at, verify_test
from nodeproof.llm.base import CallBudget
from nodeproof.llm.gemini import GeminiClient
from nodeproof.models import RunRecord
from nodeproof.pr.body import body, title
from nodeproof.pr.evidence import Package, collect
from nodeproof.pr.github import branch_name, default_base, new_file_diff
from nodeproof.pr.github import create as create_pull_request
from nodeproof.pr.github import run as run_command
from nodeproof.pr.scan import stop_if_secrets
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
            load_factory(entrypoint, root, config.paths),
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
    target: Annotated[str, typer.Argument(help="A run id, or the path of a generated test.")],
    allow_tool: Annotated[
        list[str] | None,
        typer.Option(help="For a run: call this tool for real. Repeatable."),
    ] = None,
    fixed_ref: Annotated[
        str | None, typer.Option(help="For a test: a git branch or commit that has the fix.")
    ] = None,
    fixed_path: Annotated[
        Path | None, typer.Option(help="For a test: a folder that has the fixed project.")
    ] = None,
) -> None:
    """Replay a run offline, or check that a generated test fails now and passes once fixed."""
    root = Path.cwd()
    try:
        config = load_config(root)
        if target.endswith(".py"):
            _verify_test(Path(target), root, fixed_ref, fixed_path)
            return
        trace = RunStore(root).load(target)
        factory = load_factory(trace.entrypoint, root, config.paths)
        result = replay_run(
            trace,
            factory,
            allow_tools=frozenset(allow_tool or []),
            root=root,
            new_redactor=config.new_redactor,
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


def _verify_test(path: Path, root: Path, ref: str | None, folder: Path | None) -> None:
    store = RunStore(root)
    saved = _find_generated(store, path.stem)
    if not path.is_file() or path.read_text(encoding="utf-8") != saved.test.source:
        raise NodeproofError(f"{path} is missing or was edited after nodeproof wrote it")
    if ref and folder:
        raise NodeproofError("Give either --fixed-ref or --fixed-path, not both")
    correction = saved.correction
    if ref:
        with source_at(ref, root) as fixed:
            result = verify_test(saved.test, path, root, fixed=fixed, fixed_source=f"git {ref}")
    elif folder:
        fixed = folder.resolve()
        result = verify_test(saved.test, path, root, fixed=fixed, fixed_source="a local folder")
    else:
        result = verify_test(saved.test, path, root, correction=correction)
    store.write_note(saved.test.fixture.run_id, VERIFICATION, result)
    _print_verification(result)
    if not result.verified:
        raise typer.Exit(1)


def _find_generated(store: RunStore, name: str) -> SavedTest:
    for run in sorted(store.runs.glob("*")) if store.runs.is_dir() else []:
        saved = store.read_note(run.name, GENERATED, SavedTest) if run.is_dir() else None
        if saved is not None and saved.test.name == name:
            return saved
    raise NodeproofError(f"No generated test named {name} in {store.runs}")


def _print_verification(result: Verification) -> None:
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
    typer.echo("Verified" if result.verified else f"NOT verified: {_safe(result.problem or '')}")


@app.command()
def generate(
    run_id: Annotated[str, typer.Argument(help="The failed run.")],
    node: Annotated[
        str | None, typer.Option(help="The node at fault. Without it, the diagnosis decides.")
    ] = None,
    expect: Annotated[
        Path | None,
        typer.Option(
            help="JSON file with the checks. Without it, they come from the diagnosis or Gemini."
        ),
    ] = None,
    stub: Annotated[
        Path | None,
        typer.Option(help="JSON file with answers for tool calls that only fixed code makes."),
    ] = None,
    live: Annotated[
        bool, typer.Option("--live", help="For prompt bugs: test repeatedly with the real model.")
    ] = False,
    out: Annotated[Path, typer.Option(help="Folder for the test.")] = Path("tests/nodeproof"),
    yes: Annotated[
        bool, typer.Option("--yes", help="Save without asking. Only with --expect.")
    ] = False,
    replace: Annotated[bool, typer.Option("--replace", help="Overwrite an earlier test.")] = False,
) -> None:
    """Write a pytest test for one node, after you confirm what it checks."""
    root = Path.cwd()
    store = RunStore(root)
    try:
        trace = store.load(run_id)
        config = load_config(root)
        label = store.read_note(run_id, LABEL, HumanLabel)
        note = label.should_have_happened if label else None
        nodes = graph_nodes(load_factory(trace.entrypoint, root, config.paths))
        diagnosis = store.read_note(run_id, DIAGNOSIS, Diagnosis)
        node = node or _diagnosed_node(diagnosis)
        correction = diagnosis.correction_for(node) if diagnosis else None
        derived = None
        if correction is not None:
            step = next(s for s in steps_of(trace) if s.node == node)
            derived = checks_from(correction, step)
        if expect is not None:
            expectation = read_expectation(_read_json(expect))
        elif derived is not None and not yes:
            typer.echo(f"From the correction of {node!r} that fixed the run in the diagnosis.")
            expectation = derived
        else:
            if yes:
                raise NodeproofError("--yes needs --expect. Suggested checks must be confirmed")
            typer.echo(
                f"Asking {config.model} to suggest checks, using the redacted trace.", err=True
            )
            client = GeminiClient(gemini_api_key(root), config.model, budget=CallBudget(5))
            expectation, reason = propose(
                trace,
                client,
                node=node,
                nodes=nodes,
                note=note,
                description=config.description,
            )
            typer.echo(f"Suggested because: {_safe(reason)}")
        folder = (root / out).resolve()
        fixture = make_fixture(trace, node, config.paths, _read_json(stub) if stub else None)
        test = render(
            trace,
            node,
            expectation,
            fixture,
            nodes=nodes,
            note=note,
            folder=folder,
            root=root,
            live=live,
        )
        typer.echo("The test will check that:")
        for check in expectation.checks:
            typer.echo(f"  - {_safe(describe(check))}")
        if not yes and not typer.confirm("Is that what should have happened? Save the test?"):
            typer.echo("Nothing was saved")
            raise typer.Exit(1)
        path, _ = write(test, folder, replace=replace)
        store.remove_note(run_id, VERIFICATION)  # it was about the earlier test
        store.write_note(
            run_id, GENERATED, SavedTest(test=test, expectation=expectation, correction=correction)
        )
    except NodeproofError as error:
        _stop(error)
    typer.echo(f"Wrote {path.relative_to(root)}")
    typer.echo(f"Next: nodeproof verify {path.relative_to(root).as_posix()}")


@app.command()
def pr(
    run_id: Annotated[str, typer.Argument(help="The run whose verified test to propose.")],
    create: Annotated[
        bool, typer.Option("--create", help="Open the pull request, after asking you.")
    ] = False,
    base: Annotated[str | None, typer.Option(help="Branch to merge into.")] = None,
    folder: Annotated[
        Path, typer.Option("--tests", help="Folder that holds the generated test.")
    ] = Path("tests/nodeproof"),
) -> None:
    """Show the pull request for a verified test. Nothing is sent unless you use --create."""
    root = Path.cwd()
    try:
        config = load_config(root)
        package = collect(RunStore(root), run_id, root, (root / folder).resolve())
        name, text = title(package), body(package)
        own_ids = [run_id, *filter(None, [package.evidence.commit])]
        texts = {**package.files, "the pull request text": f"{name}\n{text}"}
        stop_if_secrets(texts, root, config.new_redactor, own_ids)
        base = base or default_base(root)
        typer.echo(new_file_diff(package.files))
        typer.echo(f"Title:  {name}\nBranch: {branch_name(package)} into {base}\n\n{text}")
        if not create:
            typer.echo("Dry run: nothing was sent. Use --create to open this pull request")
            return
        repository = run_command("git", "remote", "get-url", "origin", cwd=root)
        shown = re.sub(r"//[^/@]*@", "//", repository)
        if not typer.confirm(f"Push the branch and open this pull request on {shown}?"):
            typer.echo("Nothing was sent")
            raise typer.Exit(1)
        url = create_pull_request(
            package,
            title=name,
            body=text,
            base=base,
            root=root,
            check=lambda project: _check_on_base(package, project, folder),
        )
    except NodeproofError as error:
        _stop(error)
    typer.echo(f"Opened {url}")


def _check_on_base(package: Package, project: Path, folder: Path) -> None:
    """The base branch can differ from the code the test was made with."""
    if package.live:
        return
    outcome = run_test(project / folder / f"{package.test_name}.py", project, ignore_xfail=False)
    if outcome.result != "xfailed":
        raise NodeproofError(
            f"On the base branch the test ended as {outcome.result}, not as the known failure. "
            f"Nothing was pushed. {outcome.message or ''}"
        )


def _diagnosed_node(diagnosis: Diagnosis | None) -> str:
    if diagnosis is None:
        raise NodeproofError("Name the node with --node, or run `nodeproof diagnose` first")
    if len(diagnosis.nodes) != 1:
        raise NodeproofError("The diagnosis did not settle on one node. Name it with --node")
    return diagnosis.nodes[0]


@app.command()
def diagnose(
    run_id: Annotated[str, typer.Argument(help="The failed run.")],
    expect: Annotated[
        Path | None,
        typer.Option(help="JSON file with checks on the whole run. Without it, Gemini suggests."),
    ] = None,
    resume: Annotated[
        list[Path] | None,
        typer.Option(help="JSON file with an answer, if a corrected run pauses for a person."),
    ] = None,
    allow_tool: Annotated[
        list[str] | None,
        typer.Option(help="Call this tool for real in the experiments. Repeatable."),
    ] = None,
    live_model: Annotated[
        bool, typer.Option("--live-model", help="Let the agent call its real models.")
    ] = False,
    max_calls: Annotated[
        int, typer.Option(min=1, help="Hard limit on model calls, including the agent's own.")
    ] = 25,
    repeats: Annotated[
        int, typer.Option(min=1, help="Runs per experiment when a real model is used.")
    ] = 3,
    yes: Annotated[
        bool, typer.Option("--yes", help="Do not ask to confirm the checks. Only with --expect.")
    ] = False,
) -> None:
    """Find the node at fault: correct one node at a time and see which correction fixes the run."""
    root = Path.cwd()
    store = RunStore(root)
    try:
        trace = store.load(run_id)
        config = load_config(root)
        label = store.read_note(run_id, LABEL, HumanLabel)
        note = label.should_have_happened if label else None
        factory = load_factory(trace.entrypoint, root, config.paths)
        budget = CallBudget(max_calls)
        client = GeminiClient(gemini_api_key(root), config.model, budget=budget)
        typer.echo(
            f"Sending parts of the redacted trace to {config.model}, "
            f"with at most {max_calls} model calls.",
            err=True,
        )
        if expect is not None:
            expectation = read_expectation(_read_json(expect))
        elif yes:
            raise NodeproofError("--yes needs --expect. Suggested checks must be confirmed")
        else:
            expectation, reason = propose(
                trace,
                client,
                node=None,
                nodes=graph_nodes(factory),
                note=note,
                description=config.description,
            )
            typer.echo(f"Suggested because: {_safe(reason)}")
        typer.echo("The run should have met these checks:")
        for check in expectation.checks:
            typer.echo(f"  - {_safe(describe(check))}")
        if not yes and not typer.confirm("Is that right?"):
            typer.echo("Stopped. Write the checks yourself and pass them with --expect")
            raise typer.Exit(1)
        lab = Lab(
            trace=trace,
            factory=factory,
            root=root,
            store=store,
            expectation=expectation,
            budget=budget,
            allow_tools=frozenset(allow_tool or []),
            live_models=live_model,
            extra_resumes=[_read_json(p) for p in resume or []],
            repeats=repeats,
            new_redactor=config.new_redactor,
        )
        result = run_diagnosis(
            lab, client, description=config.description, note=note, progress=_print_suspect
        )
        store.write_note(run_id, DIAGNOSIS, result)
    except NodeproofError as error:
        _stop(error)
    for warning in result.warnings:
        typer.echo(f"Note: {_safe(warning)}")
    typer.echo(f"Model calls: {result.model_calls} of at most {result.max_model_calls}")
    if not result.nodes:
        typer.echo("Inconclusive: no single correction reliably fixed the run")
        raise typer.Exit(1)
    typer.echo(f"Node at fault: {' or '.join(result.nodes)}")
    if len(result.nodes) == 1:
        typer.echo(f"Next: nodeproof generate {run_id}")


def _print_suspect(result: SuspectResult) -> None:
    def show(trial: Trial | None) -> str:
        return f"{trial.passed} of {trial.runs}" if trial else "-"

    typer.echo(f"  {result.node}: {result.status.replace('_', ' ')}")
    if result.control:
        typer.echo(
            f"      came out right: {show(result.corrected)} with the correction, "
            f"{show(result.control)} without"
        )
    if result.detail:
        typer.echo(f"      {_safe(result.detail)}")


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
