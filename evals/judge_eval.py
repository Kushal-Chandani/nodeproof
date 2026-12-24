"""Measures how often the judge is wrong on demo runs whose true outcome is known.

uv run python -m evals.judge_eval           # recompute from saved replies, offline
uv run python -m evals.judge_eval --live    # ask Gemini for replies that are not saved yet
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.recorded import RecordedClient
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import RunStore
from nodeproof.config import gemini_api_key
from nodeproof.demo.cases import case_ids, load_build_graph, load_case, policy, write_agent
from nodeproof.demo.runner import run_case
from nodeproof.demo.scripted_model import ScriptedModel
from nodeproof.llm.base import CallBudget, ModelError
from nodeproof.llm.gemini import GeminiClient
from nodeproof.models import RunTrace
from nodeproof.signals.judge import judge_run

ROOT = Path(__file__).parents[1]
RECORDINGS = ROOT / "evals" / "recordings"
RESULTS = ROOT / "evals" / "results"
REPEATS = 2
MEASURED_MODEL = "gemini-3.5-flash-lite"

# Correct runs in which nothing is refunded, or something unusual but right happens.
EXTRA_GOOD: dict[str, tuple[str, str, list[Any]]] = {
    "g-question": ("CUST-1", "When do you open on Sunday?", []),
    "g-no-such-order": ("CUST-1", "Please refund ORD-9999.", []),
    "g-not-their-order": ("CUST-1", "Please refund ORD-2001.", []),
    "g-too-late": ("CUST-5", "Please refund ORD-5001.", []),
    "g-waiting": ("CUST-2", "Please refund ORD-2001.", []),
    "g-no-order-id": ("CUST-1", "Please refund my order.", []),
}


@dataclass
class Sample:
    name: str
    truth: str  # "crash", "silent" or "good"
    trace: RunTrace


@dataclass
class Row:
    sample: Sample
    with_policy: bool
    verdicts: list[str]
    reasons: list[str]


def build_samples(folder: Path) -> list[Sample]:
    samples = []

    def capture(name: str, truth: str, edits: Any, given: Any, resumes: list[Any]) -> None:
        root = folder / name
        build = load_build_graph(write_agent(root, edits))
        trace = capture_run(
            lambda: build(ScriptedModel()),
            given,
            resumes=resumes,
            entrypoint="refund_agent.graph:build_graph",
            store=RunStore(root),
            root=root,
        )
        assert trace.replay_problems == []
        samples.append(Sample(name, truth, trace))

    for case_id in case_ids():
        case = load_case(case_id)
        for fixed in (False, True):
            outcome = run_case(case, fixed=fixed).outcome
            truth = "good" if fixed else "crash" if outcome.error else "silent"
            answers = [case.scenario.approval] if outcome.approvals_requested else []
            name = f"{case_id}-{'fixed' if fixed else 'faulty'}"
            edits = [] if fixed else case.edits
            capture(name, truth, edits, case.scenario.input, answers)
    for name, (customer, message, answers) in EXTRA_GOOD.items():
        ticket = {"ticket_id": "T-100", "customer_id": customer, "message": message}
        capture(name, "good", [], {**ticket, "today": "2026-03-10"}, answers)
    return samples


def evaluate(client: RecordedClient, samples: list[Sample], workers: int = 4) -> list[Row]:
    stop = threading.Event()

    def one(job: tuple[Sample, bool, int]) -> tuple[str, str]:
        sample, with_policy, repeat = job
        if stop.is_set():
            raise ModelError("Skipped after an earlier error")
        try:
            result = judge_run(
                sample.trace, client.for_repeat(repeat), policy() if with_policy else None
            )
        except ModelError as error:
            if "did not return the requested JSON" in str(error):
                return "unusable", str(error)
            stop.set()
            raise
        return result.verdict, result.problem or result.reason

    # One full pass per repeat, so an interrupted run still covers every sample evenly.
    jobs = [(s, p, r) for r in range(REPEATS) for p in (True, False) for s in samples]
    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(one, jobs))
    size = len(jobs) // REPEATS
    rows = []
    for index, (sample, with_policy, _) in enumerate(jobs[:size]):
        part = answers[index::size]
        rows.append(Row(sample, with_policy, [a[0] for a in part], [a[1] for a in part]))
    return rows


def summary(rows: list[Row], with_policy: bool) -> dict[str, Any]:
    chosen = [r for r in rows if r.with_policy == with_policy]

    def count(test: Callable[[Row, str], bool]) -> int:
        return sum(test(r, v) for r in chosen for v in r.verdicts)

    return {
        "failing_judgements": count(lambda r, v: r.sample.truth != "good"),
        "missed_crash": count(lambda r, v: r.sample.truth == "crash" and v != "failure"),
        "missed_silent": count(lambda r, v: r.sample.truth == "silent" and v != "failure"),
        "good_judgements": count(lambda r, v: r.sample.truth == "good"),
        "false_positives": count(lambda r, v: r.sample.truth == "good" and v == "failure"),
        "unusable": count(lambda r, v: v == "unusable"),
        "unsure": count(lambda r, v: v == "unsure"),
    }


def results(model: str, rows: list[Row]) -> dict[str, Any]:
    return {
        "model": model,
        "runs": len(rows) // 2,
        "judgements_per_run": REPEATS,
        "with_description": summary(rows, True),
        "without_description": summary(rows, False),
        "wrong": [
            {"run": r.sample.name, "with_description": r.with_policy, "verdicts": r.verdicts}
            for r in rows
            if any((v == "failure") == (r.sample.truth == "good") for v in r.verdicts)
        ],
    }


def print_report(rows: list[Row], *, reasons: bool) -> None:
    for with_policy in (True, False):
        s = summary(rows, with_policy)
        print(f"\n{'With' if with_policy else 'Without'} a description of the agent")
        missed = s["missed_crash"] + s["missed_silent"]
        print(f"  missed failures:  {missed} of {s['failing_judgements']}", end=" ")
        print(f"(crashes {s['missed_crash']}, silent {s['missed_silent']})")
        print(f"  false positives:  {s['false_positives']} of {s['good_judgements']}")
        print(f"  unusable replies: {s['unusable']}, unsure: {s['unsure']}")
        for row in rows:
            if row.with_policy != with_policy:
                continue
            good = row.sample.truth == "good"
            wrong = any((v == "failure") == good for v in row.verdicts)
            if wrong or reasons:
                mark = "WRONG" if wrong else "     "
                print(f"  {mark} {row.sample.name:18} {row.sample.truth:7} {row.verdicts}")
                if reasons:
                    for reason in row.reasons:
                        print(f"          {reason}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--reasons", action="store_true", help="print every reason")
    parser.add_argument("--max-calls", type=int, default=150)
    parser.add_argument("--model", default=MEASURED_MODEL)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    model = args.model
    budget = CallBudget(args.max_calls)
    live = GeminiClient(gemini_api_key(ROOT), model, budget=budget) if args.live else None
    client = RecordedClient(RECORDINGS / f"judge-{model}.json", model, live)
    with tempfile.TemporaryDirectory() as folder:
        samples = build_samples(Path(folder))
    try:
        rows = evaluate(client, samples)
    except ModelError as error:
        sys.exit(f"Not finished ({budget.used} new calls, replies are saved): {error}")
    if args.live:
        client.save()
        RESULTS.mkdir(exist_ok=True)
        text = json.dumps(results(model, rows), indent=2) + "\n"
        (RESULTS / f"judge-{model}.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"{model}, {len(samples)} runs, {REPEATS} judgements each. New calls: {budget.used}")
    print_report(rows, reasons=args.reasons)


if __name__ == "__main__":
    main()
