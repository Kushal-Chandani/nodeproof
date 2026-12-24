"""Every planted failure must fail in the intended way, and its fixed version must pass."""

from __future__ import annotations

import socket
from collections import Counter
from pathlib import Path

import pytest

from evals.answer_key import load_answer_key
from nodeproof.demo.cases import Edit, case_ids, load_case, write_agent
from nodeproof.demo.runner import differences, run_case

KEY = load_answer_key()


def test_key_covers_exactly_the_shipped_cases() -> None:
    assert case_ids() == sorted(KEY)
    assert len(KEY) == 10


@pytest.mark.parametrize("case_id", case_ids())
def test_faulty_version_fails_as_intended(case_id: str) -> None:
    case, answer = load_case(case_id), KEY[case_id]
    result = run_case(case)
    assert differences(case.scenario.expected, result.outcome) == answer.wrong_fields
    assert result.outcome.error == answer.error


@pytest.mark.parametrize("case_id", case_ids())
def test_fixed_version_passes(case_id: str) -> None:
    case = load_case(case_id)
    result = run_case(case, fixed=True)
    assert result.exception is None
    assert result.outcome == case.scenario.expected


@pytest.mark.parametrize("case_id", case_ids())
def test_guilty_node_runs_and_distance_is_right(case_id: str) -> None:
    answer = KEY[case_id]
    result = run_case(load_case(case_id))
    # A node that crashes emits no update, so it is not in the path.
    ran = [*result.path, answer.surfaces_at] if answer.error else result.path
    assert ran.index(answer.surfaces_at) - ran.index(answer.guilty_node) == answer.nodes_later


def test_mix_of_failures() -> None:
    assert Counter(a.category for a in KEY.values()) == {
        "crash": 2,
        "routing": 2,
        "tool_arguments": 2,
        "prompt": 2,
        "lost_state": 1,
        "delayed": 1,
    }
    assert sum(a.nodes_later >= 2 for a in KEY.values()) >= 3


@pytest.mark.parametrize("old", ["text that is not there", "return"])
def test_edit_must_match_exactly_once(tmp_path: Path, old: str) -> None:
    with pytest.raises(ValueError, match="expected 1"):
        write_agent(tmp_path, [Edit(file="nodes.py", old=old, new="x")])


def test_network_guard_is_active() -> None:
    with pytest.raises(AssertionError, match="Network access"):
        socket.create_connection(("example.com", 80))
