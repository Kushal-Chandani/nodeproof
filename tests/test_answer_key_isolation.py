"""The answer key must stay out of reach of everything except evaluation code."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from evals.answer_key import load_answer_key
from nodeproof.demo.cases import case_ids, load_case, write_agent

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "src" / "nodeproof"
SOURCES = sorted(PACKAGE.rglob("*.py"))
MAY_IMPORT_DEMO = {PACKAGE / "cli.py"}


def imported_modules(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add("." * node.level + (node.module or ""))
            found.update(f"{'.' * node.level}{node.module or ''}.{a.name}" for a in node.names)
    return found


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.relative_to(PACKAGE).as_posix())
def test_package_source_never_refers_to_the_key(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "answer_key" not in text
    assert "guilty_node" not in text or "demo" not in path.parts
    assert not any(m.split(".")[0] == "evals" for m in imported_modules(path))


@pytest.mark.parametrize(
    "path",
    [p for p in SOURCES if PACKAGE / "demo" not in p.parents and p not in MAY_IMPORT_DEMO],
    ids=lambda p: p.relative_to(PACKAGE).as_posix(),
)
def test_non_demo_code_never_imports_the_demo(path: Path) -> None:
    assert not any("demo" in m.split(".") for m in imported_modules(path))


def test_running_every_case_never_opens_the_evals_folder() -> None:
    script = """
import sys
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == "open" else None)
from nodeproof.demo.cases import case_ids, load_case
from nodeproof.demo.runner import run_case
for case_id in case_ids():
    run_case(load_case(case_id))
assert any("c01.json" in p for p in opened), "the audit hook saw nothing"
bad = [p for p in opened if "answer_key" in p or "evals" in p.replace("\\\\", "/").split("/")]
assert not bad, bad
"""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("case_id", case_ids())
def test_case_file_and_written_source_give_no_hint(case_id: str, tmp_path: Path) -> None:
    case = load_case(case_id)
    assert set(case.model_dump()) == {"id", "scenario", "edits"}
    package = write_agent(tmp_path, case.edits)
    written = {p.name: p.read_text(encoding="utf-8").lower() for p in package.iterdir()}
    original = {p.name for p in (PACKAGE / "demo" / "refund_agent").glob("*.py")}
    assert set(written) == original
    for text in written.values():
        for hint in (case_id, "bug", "planted", "guilty", "faulty", "fixme", "todo"):
            assert hint not in text


def test_key_names_real_nodes() -> None:
    from nodeproof.demo.refund_agent.graph import build_graph

    nodes = set(build_graph().nodes)
    assert {a.guilty_node for a in load_answer_key().values()} <= nodes
