"""Writes the pull request text.

Anything that comes from a trace, a person, or a model goes through ``code``. GitHub shows it as
literal text there: no mentions, links, images, HTML, or issue references.
"""

from __future__ import annotations

import re

from nodeproof.errors import NodeproofError
from nodeproof.generate.verify import Outcome
from nodeproof.pr.evidence import Package

MAX_TEXT = 300
MAX_BODY = 60_000  # GitHub allows 65,536 characters
INSTALL = 'uv add --dev "nodeproof @ git+https://github.com/Kushal-Chandani/nodeproof"'
STATUS = {
    "fixed": "correcting it fixed the run",
    "unreliable": "correcting it helped only sometimes",
    "not_fixed": "correcting it did not fix the run",
    "already_correct": "nothing to correct was found, so not tested",
    "inconclusive": "could not be decided",
    "not_tested": "not tested",
}


def code(text: str, limit: int = MAX_TEXT) -> str:
    """Untrusted text as one line of inline code that it cannot break out of."""
    clean = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    if len(clean) > limit:
        clean = clean[:limit] + "..."
    if not clean:
        return "(empty)"
    fence = "`" * (max((len(run) for run in re.findall(r"`+", clean)), default=0) + 1)
    return f"{fence} {clean} {fence}"


def cell(text: str) -> str:
    """The same for a table, where a pipe would end the cell even inside code."""
    return code(text, 80).replace("|", "\\|")


def title(package: Package) -> str:
    return f"Add a regression test for a known agent failure ({package.test_name})"


def body(package: Package) -> str:
    e, v = package.evidence, package.evidence.verification
    test = next(p for p in package.files if p.endswith(".py"))
    lines = [
        "This adds one test that reproduces a recorded failure of the agent. "
        "It does not change any application code.",
        "",
        "## What failed",
        "",
        f"- Recorded run {code(e.run_id)} ended as {code(e.outcome)}.",
    ]
    if e.error:
        lines.append(f"- Error: {code(e.error)}")
    if e.should_have_happened:
        lines.append(f"- What should have happened: {code(e.should_have_happened, 1000)}")
    lines.append(f"- Code version: {code(e.commit) if e.commit else 'unknown'}")
    if e.uncommitted_changes:
        lines.append("- There were uncommitted changes when the run was recorded.")
    lines += ["", "## Node at fault", ""]
    if e.node_chosen_by == "experiment":
        lines.append(
            f"{code(e.node)}. It was found by experiment: the run was continued from just before "
            "each suspect, once with a corrected result and once without."
        )
    elif any(s.node == e.node and s.status == "fixed" for s in e.suspects):
        lines.append(
            f"{code(e.node)}. A person chose it. Correcting it fixed the run, but the experiments "
            "alone did not settle on this node."
        )
    else:
        lines.append(f"{code(e.node)}. A person named it. No experiment confirmed it.")
    if e.suspects:
        lines += [
            "",
            "| Node | Result | Right with correction | Right without |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {cell(s.node)} | {STATUS.get(s.status, 'unknown')} | "
            f"{s.with_correction or '-'} | {s.without_correction or '-'} |"
            for s in e.suspects
        ]
    lines += ["", "## What the test checks", "", *(f"- {code(c, 500)}" for c in e.checks)]
    lines += ["", "## Before and after", "", "| | Result |", "|---|---|"]
    lines.append(f"| Current code | {_outcome(v.before)} |")
    if v.after:
        name = "Fixed code" if v.evidence == "fixed_code" else "Corrected output"
        lines.append(f"| {name} | {_outcome(v.after)} |")
    lines.append("")
    if v.evidence == "fixed_code":
        lines.append(
            f"**Evidence: fixed code** (from {code(v.fixed_source or 'unknown')}). The same test "
            "fails on the current code and passes on the fixed code."
        )
    else:
        lines.append(
            "**Evidence: corrected output. This is weaker.** The node was replaced by the right "
            "answer. That shows the test can pass, but not that any fix works."
        )
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in _limitations(package)]
    prefix = "NODEPROOF_LIVE=1 " if package.live else ""
    lines += [
        "",
        "## Reproduce",
        "",
        "The test needs nodeproof as a development dependency:",
        "",
        "```bash",
        INSTALL,
        f"{prefix}uv run pytest --runxfail {test}",
        "```",
        "",
        "This should fail until the bug is fixed."
        + ("" if package.live else " Without `--runxfail` it counts as an expected failure."),
    ]
    text = "\n".join(lines) + "\n"
    if len(text) > MAX_BODY:
        raise NodeproofError("The pull request text is too long for GitHub")
    return text


def _outcome(outcome: Outcome) -> str:
    if outcome.live:
        return str(outcome.live).replace("|", "\\|")
    kind = (outcome.exception or "").split(":")[-1]
    return f"{outcome.result} with {cell(kind)}" if kind else outcome.result


def _limitations(package: Package) -> list[str]:
    e = package.evidence
    items = [
        "The test runs this one node from its saved state. It does not cover later nodes.",
        "Tools are answered from the recording, so it cannot catch a bug inside a tool.",
        "The fixture was redacted automatically, which is best effort. Please check it.",
    ]
    if package.live:
        items.append(
            "It calls a real model and is skipped unless `NODEPROOF_LIVE` is set. A small number "
            "of runs estimates a failure rate and does not prove a fix."
        )
    else:
        items.append("It is marked as an expected failure. Remove the marker with the fix.")
    if e.node_chosen_by == "experiment":
        items.append(
            f"{code(e.diagnosis_model or 'A model')} suggested the corrections that were tried."
        )
    open_nodes = [s.node for s in e.suspects if s.status in ("inconclusive", "not_tested")]
    if open_nodes:
        shown = ", ".join(code(n, 80) for n in open_nodes)
        items.append(f"Not ruled out: {shown}.")
    return items
