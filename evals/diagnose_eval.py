"""Measures how often nodeproof names the right node, against simply asking Gemini.

uv run python -m evals.diagnose_eval           # recompute from saved replies, offline
uv run python -m evals.diagnose_eval --live    # ask Gemini for replies that are not saved yet
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.answer_key import load_answer_key
from evals.generate_eval import MODEL, RECORDINGS, RESULTS, ROOT
from evals.recorded import RecordedClient
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import RunStore
from nodeproof.config import gemini_api_key
from nodeproof.demo.cases import (
    Case,
    Outcome,
    case_ids,
    load_build_graph,
    load_case,
    policy,
    write_agent,
)
from nodeproof.demo.runner import run_case
from nodeproof.demo.scripted_model import ScriptedModel
from nodeproof.diagnose.fork import Lab
from nodeproof.diagnose.verdict import Diagnosis, diagnose
from nodeproof.errors import NodeproofError
from nodeproof.generate.expectation import Expectation
from nodeproof.generate.propose import read_expectation
from nodeproof.llm.base import CallBudget, ModelClient, ModelReply
from nodeproof.llm.gemini import GeminiClient

REPEATS = 2
FILE = f"diagnose-{MODEL}.json"
TOOLS = frozenset({"get_order", "get_policy", "issue_refund", "send_reply"})  # all fake


def expected_checks(outcome: Outcome) -> Expectation:
    """The right outcome as checks. Built the same way for every case, so it gives no hints."""
    checks: list[dict[str, Any]] = [
        {"kind": "state_value", "path": ["resolution"], "equals": outcome.resolution}
    ]
    checks += [
        {"kind": "tool_called", "tool": "issue_refund", "args": r.model_dump()}
        for r in outcome.refunds
    ] or [{"kind": "tool_not_called", "tool": "issue_refund"}]
    if outcome.approvals_requested:
        checks.append({"kind": "visited", "node": "approval"})
    return read_expectation(checks)


def heldout() -> dict[str, dict[str, Any]]:
    """Bugs written after the method was frozen, to see how it does on ones it was not tuned on."""
    data = json.loads((ROOT / "evals" / "heldout.json").read_text(encoding="utf-8"))
    return {d["case"]["id"]: d for d in data}


def find_case(case_id: str) -> Case:
    if case_id in case_ids():
        return load_case(case_id)
    return Case.model_validate(heldout()[case_id]["case"])


def right_answers() -> dict[str, str]:
    known = {case: answer.guilty_node for case, answer in load_answer_key().items()}
    return known | {case: d["answer"] for case, d in heldout().items()}


class Counted:
    """Counts requests, including those answered from a file."""

    def __init__(self, inner: ModelClient, budget: CallBudget) -> None:
        self._inner, self._budget = inner, budget

    @property
    def model(self) -> str:
        return self._inner.model

    def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
        self._budget.spend()
        return self._inner.generate(system, prompt, schema)


def diagnose_case(
    case_id: str, folder: Path, client: ModelClient, description: str | None
) -> Diagnosis:
    case = find_case(case_id)
    build = load_build_graph(write_agent(folder, case.edits))
    approval = [] if case.scenario.approval is None else [case.scenario.approval]
    paused = run_case(case).outcome.approvals_requested
    store = RunStore(folder)
    trace = capture_run(
        lambda: build(ScriptedModel()),
        case.scenario.input,
        resumes=approval if paused else [],
        entrypoint="refund_agent.graph:build_graph",
        store=store,
        root=folder,
    )
    budget = CallBudget(100)
    lab = Lab(
        trace=trace,
        factory=lambda: build(ScriptedModel()),
        root=folder,
        store=store,
        expectation=expected_checks(case.scenario.expected),
        budget=budget,
        allow_tools=TOOLS,
        live_models=True,
        extra_resumes=[] if paused else approval,
    )
    return diagnose(lab, Counted(client, budget), description=description)


@dataclass
class Job:
    case: str
    repeat: int
    with_description: bool


def run_job(job: Job, live: bool, part: Path) -> tuple[Job, Diagnosis | str, RecordedClient]:
    model = GeminiClient(gemini_api_key(ROOT), MODEL, budget=CallBudget(40)) if live else None
    client = RecordedClient(part, MODEL, model)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        try:
            result: Diagnosis | str = diagnose_case(
                job.case,
                Path(folder),
                client.for_repeat(job.repeat),
                policy() if job.with_description else None,
            )
        except NodeproofError as error:
            result = str(error)
    client.forget_live()
    return job, result, client


def evaluate(
    cases: list[str],
    *,
    live: bool,
    workers: int,
    progress: Callable[[str], None] = lambda text: None,
) -> list[tuple[Job, Diagnosis | str]]:
    """Every job runs in its own process, because replay patches the whole process."""
    client = RecordedClient(RECORDINGS / FILE, MODEL)
    jobs = [Job(c, r, True) for r in range(REPEATS) for c in cases]
    done = []
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(workers) as pool:
        futures = []
        for index, job in enumerate(jobs):
            part = Path(folder) / f"{index}.json"
            if (RECORDINGS / FILE).is_file():
                part.write_bytes((RECORDINGS / FILE).read_bytes())
            futures.append(pool.submit(run_job, job, live, part))
        for future in as_completed(futures):
            job, result, used = future.result()
            if live:
                client.merge(used)
            done.append((job, result))
            progress(
                f"{job.case} #{job.repeat}: {result if isinstance(result, str) else result.nodes}"
            )
    if live and not any(isinstance(r, str) for _, r in done):
        client.save()
    return sorted(done, key=lambda d: (d[0].case, d[0].repeat))


def score(done: list[tuple[Job, Diagnosis | str]]) -> dict[str, Any]:
    answers = right_answers()
    rows = []
    for job, result in done:
        right = answers[job.case]
        if isinstance(result, str):
            rows.append({"case": job.case, "repeat": job.repeat, "error": result})
            continue
        ranking = result.ranking
        rows.append(
            {
                "case": job.case,
                "repeat": job.repeat,
                "right_answer": right,
                "nodeproof": result.nodes,
                "statuses": {s.node: s.status for s in result.suspects},
                "top1": result.nodes == [right],
                "top3": right in ranking[:3],
                "asking_gemini": result.model_ranking,
                "baseline_top1": result.model_ranking[:1] == [right],
                "baseline_top3": right in result.model_ranking[:3],
                "model_calls": result.model_calls,
            }
        )
    good = [r for r in rows if "error" not in r]

    def count(name: str) -> int:
        return sum(bool(r[name]) for r in good)

    return {
        "model": MODEL,
        "cases": len({r["case"] for r in rows}),
        "repeats": REPEATS,
        "diagnoses": len(rows),
        "errors": len(rows) - len(good),
        "nodeproof": {
            "top1": count("top1"),
            "top3": count("top3"),
            "inconclusive": sum(not r["nodeproof"] for r in good),
            "wrong": sum(bool(r["nodeproof"]) and not r["top1"] for r in good),
        },
        "asking_gemini": {"top1": count("baseline_top1"), "top3": count("baseline_top3")},
        "rows": rows,
    }


def print_report(result: dict[str, Any]) -> None:
    n, ours, baseline = result["diagnoses"], result["nodeproof"], result["asking_gemini"]
    print(f"{result['model']}: {result['cases']} cases, {result['repeats']} times each")
    print(f"  nodeproof      top-1 {ours['top1']}/{n}   top-3 {ours['top3']}/{n}")
    print(f"                 wrong {ours['wrong']}, inconclusive {ours['inconclusive']}")
    print(f"  asking Gemini  top-1 {baseline['top1']}/{n}   top-3 {baseline['top3']}/{n}")
    for row in result["rows"]:
        if "error" in row:
            print(f"  ERROR {row['case']} #{row['repeat']}: {row['error']}")
        elif not (row["top1"] and row["baseline_top1"]):
            print(
                f"  {row['case']} #{row['repeat']}: right {row['right_answer']}, nodeproof "
                f"{row['nodeproof'] or 'inconclusive'}, Gemini {row['asking_gemini'][:3]}"
            )
            print(f"         {row['statuses']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    cases = [*case_ids(), *heldout()]
    if args.live:
        done = evaluate(
            cases, live=True, workers=args.workers, progress=lambda t: print(t, flush=True)
        )
    else:
        done = evaluate(cases, live=False, workers=args.workers)
    results = {
        "tuned_on": score([d for d in done if d[0].case in case_ids()]),
        "held_out": score([d for d in done if d[0].case not in case_ids()]),
    }
    for name, result in results.items():
        print(f"\n{name.replace('_', ' ').capitalize()}:")
        print_report(result)
    if args.live and not any(r["errors"] for r in results.values()):
        text = json.dumps(results, indent=2) + "\n"
        (RESULTS / FILE).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
