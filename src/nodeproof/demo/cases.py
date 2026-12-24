"""Loads demo cases and writes the matching agent source to a folder.

A case is a scenario plus small text edits to the correct agent. Case files do not say which
node is at fault. Diagnosis code must never import this package.
"""

from __future__ import annotations

import importlib.util
import itertools
import sys
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import Any

from pydantic import BaseModel, ConfigDict

AGENT_PACKAGE = "refund_agent"
_load_counter = itertools.count(1)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Edit(_Strict):
    file: str
    old: str
    new: str


class Refund(_Strict):
    order_id: str
    amount_cents: int


class Outcome(_Strict):
    """What happened from the customer's point of view."""

    resolution: str | None
    refunds: list[Refund]
    approvals_requested: int
    error: str | None = None


class Scenario(_Strict):
    input: dict[str, Any]
    approval: dict[str, Any] | None = None
    expected: Outcome


class Case(_Strict):
    id: str
    scenario: Scenario
    edits: list[Edit]


def case_ids() -> list[str]:
    folder = resources.files("nodeproof.demo") / "cases"
    return sorted(f.name.removesuffix(".json") for f in folder.iterdir() if f.name[-5:] == ".json")


def load_case(case_id: str) -> Case:
    if case_id not in case_ids():
        raise KeyError(f"Unknown demo case {case_id!r}. Known cases: {', '.join(case_ids())}")
    path = resources.files("nodeproof.demo") / "cases" / f"{case_id}.json"
    return Case.model_validate_json(path.read_text(encoding="utf-8"))


def policy() -> str:
    """What the correct agent is supposed to do, in business terms."""
    return (resources.files("nodeproof.demo") / "policy.txt").read_text(encoding="utf-8")


def write_agent(target: Path, edits: list[Edit]) -> Path:
    """Write the agent source to ``target/refund_agent``, applying each edit exactly once."""
    source = resources.files("nodeproof.demo") / AGENT_PACKAGE
    files = {
        f.name: f.read_text(encoding="utf-8") for f in source.iterdir() if f.name.endswith(".py")
    }
    for edit in edits:
        found = files[edit.file].count(edit.old)
        if found != 1:
            raise ValueError(f"Edit to {edit.file} matched {found} times, expected 1")
        files[edit.file] = files[edit.file].replace(edit.old, edit.new)

    package = target / AGENT_PACKAGE
    package.mkdir(parents=True)
    for name, text in files.items():
        (package / name).write_text(text, encoding="utf-8", newline="\n")
    return package


def load_build_graph(package: Path) -> Callable[..., Any]:
    """Import the agent from ``package`` under a fresh module name and return its factory."""
    name = f"_agent_{next(_load_counter)}"
    _import(name, package / "__init__.py", search=[str(package)])
    graph = _import(f"{name}.graph", package / "graph.py")
    factory: Callable[..., Any] = graph.build_graph
    return factory


def _import(name: str, path: Path, search: list[str] | None = None) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=search)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
