"""Recomputes the published accuracy offline, and checks that diagnosis cannot cheat."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from evals.demo_replies import PATH, Collector
from evals.diagnose_eval import (
    FILE,
    GROUPS,
    cases_in,
    diagnose_case,
    evaluate,
    find_case,
    heldout,
    score,
)
from evals.generate_eval import MODEL, RECORDINGS, RESULTS, ROOT
from evals.recorded import RecordedClient
from nodeproof.demo.cases import policy
from nodeproof.demo.runner import differences, run_case
from nodeproof.demo.tour import tour
from nodeproof.llm.base import ModelReply


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("path", sorted(RESULTS.glob("diagnose-*.json")), ids=lambda p: p.stem)
def test_published_accuracy_can_be_reproduced(path: Path, group: str) -> None:
    published = json.loads(path.read_text(encoding="utf-8"))[group]
    model = published["model"]
    code = published["showed_code"]
    done = evaluate(cases_in(group), live=False, workers=3, model=model, code=code)
    assert score(done, model, code) == published
    assert published["errors"] == 0


@pytest.mark.parametrize("case_id", [*heldout()])
def test_held_out_bugs_are_real(case_id: str) -> None:
    case = find_case(case_id)
    expected = case.scenario.expected
    assert differences(expected, run_case(case).outcome)
    assert differences(expected, run_case(case, fixed=True).outcome) == []


@pytest.mark.parametrize("case_id", ["c03", "c08"])
def test_prompts_give_nothing_away(case_id: str, tmp_path: Path) -> None:
    prompts: list[str] = []
    inner = RecordedClient(RECORDINGS / FILE, MODEL).for_repeat(0)

    class Spy:
        model = MODEL

        def generate(self, system: str, prompt: str, schema: dict[str, Any]) -> ModelReply:
            prompts.append(system + prompt)
            return inner.generate(system, prompt, schema)

    diagnose_case(case_id, tmp_path, Spy(), policy())
    assert len(prompts) > 3
    for prompt in prompts:
        for hint in (case_id, "guilty", "planted", "answer_key", "evals", "faulty", str(tmp_path)):
            assert hint not in prompt


def test_diagnosis_never_opens_the_answer_key(tmp_path: Path) -> None:
    script = """
import sys
from pathlib import Path
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == "open" else None)
from evals.diagnose_eval import FILE, MODEL, RECORDINGS, RecordedClient, diagnose_case, policy
client = RecordedClient(RECORDINGS / FILE, MODEL).for_repeat(0)
diagnose_case("c02", Path(sys.argv[1]), client, policy())
assert any("diagnose-" in p for p in opened), "the audit hook saw nothing"
bad = [p for p in opened if p.endswith(("answer_key.json", "heldout.json"))]
assert not bad, bad
"""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_the_demo_uses_replies_from_the_evaluation() -> None:
    collector = Collector()
    tour(collector)
    assert json.loads(PATH.read_text(encoding="utf-8")) == collector.replies
