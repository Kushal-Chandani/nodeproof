from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nodeproof.demo.cases import Case, load_build_graph, write_agent
from nodeproof.demo.refund_agent.tools import Backend
from nodeproof.demo.scripted_model import ScriptedModel

Factory = Callable[[], Any]


def demo_factory(case: Case, folder: Path, *, fixed: bool = False) -> tuple[Factory, Backend]:
    build = load_build_graph(write_agent(folder, [] if fixed else case.edits))
    backend = Backend()
    return lambda: build(ScriptedModel(), backend), backend


def resumes(case: Case) -> list[Any]:
    # A case has an approval only if its correct run pauses. A faulty run may not get that far.
    return [] if case.scenario.approval is None else [case.scenario.approval]


def all_bytes(folder: Path) -> bytes:
    return b"".join(p.read_bytes() for p in folder.rglob("*") if p.is_file())


def forget(module: str) -> None:
    for name in [m for m in sys.modules if m.split(".")[0] == module]:
        del sys.modules[name]
