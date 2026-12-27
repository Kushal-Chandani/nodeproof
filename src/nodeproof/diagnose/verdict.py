"""Tests the suspects one at a time and says which node is at fault, or that it cannot tell."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ConfigDict

from nodeproof.diagnose.correct import UnusableCorrectionError, propose_correction, source_of
from nodeproof.diagnose.fork import Lab, Trial
from nodeproof.diagnose.rank import MAX_SUSPECTS, Step, Suspect, rank, steps_of
from nodeproof.errors import NodeproofError
from nodeproof.generate.expectation import Expectation, verdict
from nodeproof.llm.base import BadReplyError, BudgetExceededError, ModelClient
from nodeproof.models import Correction

Status = Literal[
    "fixed",  # the run is right with the correction, and wrong without it, every time
    "unreliable",  # the correction worked only some of the time
    "not_fixed",
    "already_correct",  # the model found nothing to correct, so nothing was tested
    "inconclusive",
    "not_tested",
]
ATTEMPTS = 3
_ORDER: list[Status] = [
    "fixed", "unreliable", "inconclusive", "not_tested", "not_fixed", "already_correct",
]  # fmt: skip


class SuspectResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node: str
    step: int
    score: float
    clues: list[str]
    opinion: str | None
    status: Status = "not_tested"
    detail: str = ""
    correction: Correction | None = None
    corrected: Trial | None = None
    control: Trial | None = None


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    expectation: Expectation
    model: str
    nodes: list[str]
    """The node at fault. Empty if inconclusive, several if they cannot be told apart."""
    suspects: list[SuspectResult]
    model_ranking: list[str]
    """What the model answered when simply asked, before any experiment."""
    warnings: list[str]
    model_calls: int
    max_model_calls: int
    allowed_tools: list[str]
    live_model: bool
    showed_code: bool = False

    @property
    def ranking(self) -> list[str]:
        """All nodes, best supported first."""
        return [s.node for s in self.suspects]

    def correction_for(self, node: str) -> Correction | None:
        return next(
            (s.correction for s in self.suspects if s.node == node and s.status == "fixed"), None
        )


def diagnose(
    lab: Lab,
    client: ModelClient,
    *,
    description: str | None = None,
    note: str | None = None,
    progress: Callable[[SuspectResult], None] = lambda result: None,
) -> Diagnosis:
    if lab.trace.replay_problems:
        raise NodeproofError("This run does not replay correctly, so experiments mean nothing")
    if verdict(lab.expectation, lab.trace.record) is not False:
        raise NodeproofError("The recorded run already does what is expected, or never got there")
    suspects, model_ranking = rank(lab.trace, lab.expectation, client, description)
    steps = steps_of(lab.trace)
    graph = lab.factory()
    routes, state_fields = possible_routes(graph), set(getattr(graph, "channels", {}))
    results = [
        SuspectResult(
            node=s.step.node,
            step=s.step.number,
            score=round(s.score, 3),
            clues=s.clues,
            opinion=s.opinion,
        )
        for s in suspects
    ]
    warnings = []
    for suspect, result in list(zip(suspects, results, strict=True))[:MAX_SUSPECTS]:
        try:
            code = source_of(graph.nodes[suspect.step.node].runnable) if lab.show_code else None
            if code:
                code = lab.new_redactor().text(code)
            _test(
                lab, client, suspect, result, steps, routes, state_fields, description, note, code
            )
        except BudgetExceededError as error:
            warnings.append(f"{error}, so not every suspect was tested")
            break
        progress(result)

    chosen, reason = choose([r for r in results if r.status == "fixed"], model_ranking)
    if reason:
        warnings.append(reason)
    if chosen:
        first = min(r.step for r in results if r.node in chosen)
        open_questions = [
            r.node
            for r in results
            if r.step < first and r.status in ("not_tested", "inconclusive", "unreliable")
        ]
        if open_questions:
            warnings.append(f"Earlier nodes could not be ruled out: {', '.join(open_questions)}")
    results.sort(key=lambda r: (_ORDER.index(r.status), r.step if r.status == "fixed" else 0))
    return Diagnosis(
        run_id=lab.trace.run_id,
        expectation=lab.expectation,
        model=client.model,
        nodes=chosen,
        suspects=results,
        model_ranking=model_ranking,
        warnings=warnings,
        model_calls=lab.budget.used,
        max_model_calls=lab.budget.limit,
        allowed_tools=sorted(lab.allow_tools),
        live_model=lab.live_models,
        showed_code=lab.show_code,
    )


def choose(fixed: list[SuspectResult], model_ranking: list[str]) -> tuple[list[str], str | None]:
    """The nodes that may be at fault, among those whose correction worked, and why if several.

    A later node can hide a mistake, which speaks for the earliest. But an earlier node can also
    make up for a mistake that comes after it. The model's first answer, given before it saw any
    correction, is a second opinion. Where the two disagree, neither is reliable enough to decide.
    """
    first = min((r.step for r in fixed), default=None)
    earliest = [r.node for r in fixed if r.step == first]
    favourite = next((r.node for r in fixed if r.node in model_ranking[:1]), None)
    if favourite is not None and favourite not in earliest:
        return [favourite, *earliest], (
            f"Correcting any of these fixes the run. The model suspected {favourite} first, but "
            f"{' and '.join(earliest)} ran earlier. Compare the corrections, and choose with --node"
        )
    if len(earliest) > 1:
        return earliest, "These nodes ran in parallel, and correcting either one fixes the run"
    return earliest, None


def _test(
    lab: Lab,
    client: ModelClient,
    suspect: Suspect,
    result: SuspectResult,
    steps: list[Step],
    routes: dict[str, list[str]],
    state_fields: set[str],
    description: str | None,
    note: str | None,
    code: str | None,
) -> None:
    step = suspect.step
    elsewhere = {key for s in steps if s.node != step.node for key in s.update}
    earlier: list[tuple[str, str]] = []
    for _ in range(ATTEMPTS):
        try:
            result.correction, result.detail = propose_correction(
                step,
                client,
                routes=routes.get(step.node, []),
                state_fields=state_fields,
                written_elsewhere=elsewhere,
                clues=suspect.clues,
                description=description,
                note=note,
                code=code,
                earlier=earlier,
            )
        except UnusableCorrectionError as error:
            result.status, result.detail = "inconclusive", f"The correction was unusable: {error}"
            earlier.append((error.answer, str(error)))
            continue
        except BadReplyError as error:  # any other problem with the model must end the diagnosis
            result.status, result.detail = "inconclusive", str(error)
            return
        if result.correction is None:
            result.status = "already_correct"
            return
        for correction in _variants(result.correction):
            result.correction = correction
            corrected = result.corrected = lab.run(step, correction)
            if corrected.passed or corrected.undecided:
                break
        if corrected.undecided:
            result.status, result.detail = "inconclusive", str(corrected.problem)
            return
        if corrected.passed:
            break
        result.status = "not_fixed"
        if corrected.crash is None:
            return
        # Tell only that a later step failed, never what the right outcome would be.
        problem = f"A later step then failed: {corrected.crash}"
        earlier.append((result.correction.model_dump_json(exclude={"source"}), problem))
    else:
        return

    control = result.control = lab.run(step, None, fresh=corrected.live_model)
    if control.undecided:
        result.status = "inconclusive"
        result.detail = f"The run without a correction could not be decided: {control.problem}"
    elif control.passed:
        result.status = "inconclusive"
        result.detail = (
            f"It also came out right without a correction, {control.passed} of {control.runs} times"
        )
    else:
        result.status = "fixed" if corrected.passed == corrected.runs else "unreliable"


def _variants(correction: Correction) -> list[Correction]:
    """A right tool call often makes the node write the right state, so try that alone first."""
    if correction.tool_args and correction.output:
        return [correction.model_copy(update={"output": None}), correction]
    return [correction]


def possible_routes(graph: Any) -> dict[str, list[str]]:
    """Where each node may go next, for nodes that choose. Others have no entry."""
    if not isinstance(graph, StateGraph):
        return {}
    everything = [*graph.nodes, END]
    routes: dict[str, list[str]] = {}
    for node, branches in graph.branches.items():
        ends: set[str] = set()
        for branch in branches.values():
            ends |= set(branch.ends.values()) if branch.ends else set(everything)
        routes[node] = [n for n in everything if n in ends]
    for node, spec in graph.nodes.items():
        if spec.ends:
            routes.setdefault(node, []).extend(n for n in everything if n in set(spec.ends))
    return routes
