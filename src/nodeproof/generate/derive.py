"""Turns a correction that fixed the run into checks on that one node."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from nodeproof.diagnose.rank import Step
from nodeproof.generate.expectation import (
    Check,
    Expectation,
    Missing,
    Route,
    StateValue,
    ToolCalled,
    lookup,
    same,
    tool_arguments,
)
from nodeproof.models import Correction


def checks_from(correction: Correction, step: Step) -> Expectation | None:
    """Check only what the correction changed. None if it changed nothing but wording."""
    checks: list[Check] = []
    for tool, args in correction.tool_args.items():
        call = next(c for c in step.calls if c.kind == "tool" and c.name == tool)
        before = tool_arguments(call)
        changed = {
            k: v for k, v in args.items() if not same(before.get(k), v) and not _is_wording(v)
        }
        if changed:
            checks.append(ToolCalled(tool=tool, args=changed))
    if correction.route and sorted(correction.route) != sorted(step.last.route or []):
        checks.append(Route(node=step.node, to=correction.route))
    for name, field in (correction.output or {}).items():
        for path, value in _changes(field, step.update, (name,)):
            if not _is_wording(value):
                checks.append(StateValue(path=path, equals=value))
    return Expectation(checks=checks) if checks else None


def _changes(
    new: Any, old: dict[str, Any], path: tuple[str | int, ...]
) -> Iterator[tuple[list[str | int], Any]]:
    if isinstance(new, dict) and new:
        for key, value in new.items():
            yield from _changes(value, old, (*path, key))
        return
    before = lookup(old, path)
    if isinstance(before, Missing) or not same(before, new):
        yield list(path), new


def _is_wording(value: Any) -> bool:
    """Free text can be right in many ways, so a test should not insist on one."""
    return isinstance(value, str) and " " in value.strip()
