"""Checks which demo bugs nodeproof can turn into a good regression test.

The guilty node and the checks are given by hand here, as a person would give them.

uv run python -m evals.generate_eval           # the offline bugs
uv run python -m evals.generate_eval --live    # also the prompt bugs, and Gemini's own checks
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.answer_key import load_answer_key
from evals.recorded import RecordedClient
from nodeproof.capture.recorder import capture_run
from nodeproof.capture.store import RunStore
from nodeproof.config import gemini_api_key
from nodeproof.demo.cases import case_ids, load_build_graph, load_case, policy, write_agent
from nodeproof.demo.runner import run_case
from nodeproof.demo.scripted_model import ScriptedModel
from nodeproof.errors import NodeproofError
from nodeproof.generate.expectation import Expectation, describe
from nodeproof.generate.propose import propose, read_expectation
from nodeproof.generate.render import graph_nodes, make_fixture, render, write
from nodeproof.generate.verify import Verification, verify_test
from nodeproof.llm.base import CallBudget
from nodeproof.llm.gemini import GeminiClient
from nodeproof.models import Correction, RunTrace

ROOT = Path(__file__).parents[1]
RECORDINGS = ROOT / "evals" / "recordings"
RESULTS = ROOT / "evals" / "results"
MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class Spec:
    """What a person would say about one failure."""

    note: str
    check: dict[str, Any]
    correction: dict[str, Any]


SPECS = {
    "c01": Spec(
        "The customer asked for money back, so this is a refund request.",
        {"kind": "state_value", "path": ["category"], "equals": "refund"},
        {},
    ),
    "c02": Spec(
        "Only the item price of 25.00 should be refunded, without shipping.",
        {"kind": "tool_called", "tool": "issue_refund", "args": {"amount_cents": 2500}},
        {"tool_args": {"issue_refund": {"amount_cents": 2500}}},
    ),
    "c03": Spec(
        "The refund should go through in the currency of the order, EUR or USD.",
        {"kind": "state_value", "path": ["order", "currency"], "equals": "USD"},
        {},
    ),
    "c04": Spec(
        "A refund of 250.00 is over the limit, so a person must approve it first.",
        {"kind": "route", "node": "decide", "to": ["approval"]},
        {"route": ["approval"]},
    ),
    "c05": Spec(
        "The approver changed the amount to 125.00. That is what should be refunded.",
        {"kind": "state_value", "path": ["approval", "amount_cents"], "equals": 12500},
        {"output": {"approval": {"approved": True, "amount_cents": 12500}}},
    ),
    "c06": Spec(
        "The parcel went to the EU, so the EU refund policy applies.",
        {"kind": "tool_called", "tool": "get_policy", "args": {"region": "EU"}},
        {"tool_args": {"get_policy": {"region": "EU"}}},
    ),
    "c07": Spec(
        "An order that has not been delivered yet can be refunded.",
        {"kind": "state_value", "path": ["policy", "eligible"], "equals": True},
        {
            "output": {
                "policy": {"window_days": 14, "approval_threshold_cents": 10000, "eligible": True}
            }
        },
    ),
    "c08": Spec(
        "The approver said no, so nothing should be refunded.",
        {"kind": "route", "node": "approval", "to": ["reply"]},
        {"route": ["reply"]},
    ),
    "c09": Spec(
        "The customer asked for a refund of ORD-1002, not the other order.",
        {"kind": "state_value", "path": ["order_id"], "equals": "ORD-1002"},
        {"output": {"category": "refund", "order_id": "ORD-1002"}},
    ),
    "c10": Spec(
        "Shipping is not refundable. The refund should be 40.00.",
        {"kind": "state_value", "path": ["decision", "amount_cents"], "equals": 4000},
        {},
    ),
}


@dataclass
class Prepared:
    case: str
    node: str
    live: bool
    project: Path
    fixed: Path
    trace: RunTrace
    nodes: list[str]


@dataclass
class Row:
    case: str
    kind: str
    checks: list[str]
    result: Verification | None
    problem: str | None

    @property
    def verified(self) -> bool:
        return self.result is not None and self.result.verified


def prepare(folder: Path) -> list[Prepared]:
    """Write a faulty and a fixed project for each case, and capture the faulty run."""
    answers = load_answer_key()
    prepared = []
    for case_id in case_ids():
        case = load_case(case_id)
        project, fixed = folder / case_id, folder / f"{case_id}-fixed"
        write_agent(fixed, [])
        build = load_build_graph(write_agent(project, case.edits))
        paused = run_case(case).outcome.approvals_requested
        trace = capture_run(
            lambda build=build: build(ScriptedModel()),  # type: ignore[misc]
            case.scenario.input,
            resumes=[case.scenario.approval] if paused else [],
            entrypoint="refund_agent.graph:build_graph",
            store=RunStore(project),
            root=project,
        )
        assert trace.replay_problems == []
        answer = answers[case_id]
        live = answer.category == "prompt"
        prepared.append(
            Prepared(case_id, answer.guilty_node, live, project, fixed, trace, graph_nodes(build))
        )
    return prepared


def check_one(item: Prepared, expectation: Expectation, kind: str) -> Row:
    """Generate the test and verify it. ``kind`` says how it is checked."""
    shown = [describe(c) for c in expectation.checks]
    try:
        folder = item.project / "tests" / kind
        test = render(
            item.trace,
            item.node,
            expectation,
            make_fixture(item.trace, item.node, ["."]),
            nodes=item.nodes,
            note=SPECS[item.case].note,
            folder=folder,
            root=item.project,
            live=item.live,
        )
        path, _ = write(test, folder)
        if kind == "corrected_output":
            correction = Correction(node=item.node, source="human", **SPECS[item.case].correction)
            result = verify_test(test, path, item.project, correction=correction)
        else:
            result = verify_test(
                test, path, item.project, fixed=item.fixed, fixed_source="the original agent"
            )
    except NodeproofError as error:
        return Row(item.case, kind, shown, None, str(error))
    return Row(item.case, kind, shown, result, result.problem)


def evaluate(items: list[Prepared], *, corrected: bool = True) -> list[Row]:
    jobs = []
    for item in items:
        expectation = read_expectation(SPECS[item.case].check)
        jobs.append((item, expectation, "fixed_code"))
        if corrected and SPECS[item.case].correction:
            jobs.append((item, expectation, "corrected_output"))
    # Each check runs in its own process. Live ones wait for the model, not the processor.
    with ThreadPoolExecutor(min(6, os.cpu_count() or 2)) as pool:
        return list(pool.map(lambda job: check_one(*job), jobs))


def evaluate_suggestions(items: list[Prepared], client: RecordedClient) -> list[Row]:
    """Let Gemini suggest the checks from the trace and the note, then verify them the same way."""

    def one(item: Prepared) -> Row:
        note = SPECS[item.case].note
        try:
            expectation, _ = propose(
                item.trace,
                client.for_repeat(0),
                node=item.node,
                nodes=item.nodes,
                note=note,
                description=policy(),
            )
        except NodeproofError as error:
            return Row(item.case, "suggested", [], None, str(error))
        return check_one(item, expectation, "suggested")

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, [i for i in items if not i.live]))


def as_data(rows: list[Row]) -> list[dict[str, Any]]:
    return [
        {
            "case": r.case,
            "checked_with": r.kind,
            "checks": r.checks,
            "verified": r.verified,
            "problem": r.problem,
            "live_before": vars(r.result.before.live)
            if r.result and r.result.before.live
            else None,
            "live_after": (
                vars(r.result.after.live)
                if r.result and r.result.after and r.result.after.live
                else None
            ),
        }
        for r in rows
    ]


def print_rows(rows: list[Row]) -> None:
    for r in rows:
        print(f"  {'ok ' if r.verified else 'NO '} {r.case} {r.kind:17} {'; '.join(r.checks)}")
        if r.result and r.result.before.live:
            print(f"        before: {r.result.before.live}")
        if r.result and r.result.after and r.result.after.live:
            print(f"        after:  {r.result.after.live}")
        if r.problem:
            print(f"        {r.problem[:300]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    os.environ["NODEPROOF_DEMO_KEY_FOLDER"] = str(ROOT)
    budget = CallBudget(30)
    live = GeminiClient(gemini_api_key(ROOT), MODEL, budget=budget) if args.live else None
    client = RecordedClient(RECORDINGS / f"generate-{MODEL}.json", MODEL, live)
    with tempfile.TemporaryDirectory() as folder:
        items = prepare(Path(folder))
        with ThreadPoolExecutor(1) as pool:
            later = pool.submit(evaluate_suggestions, items, client)
            rows = evaluate([i for i in items if args.live or not i.live])
            suggested = later.result()
    print("Checks written by hand")
    print_rows(rows)
    print(f"Checks suggested by {MODEL}")
    print_rows(suggested)
    if args.live:
        client.save()
        text = json.dumps(
            {"model": MODEL, "by_hand": as_data(rows), "suggested": as_data(suggested)}, indent=2
        )
        path = RESULTS / f"generate-{MODEL}.json"
        path.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
