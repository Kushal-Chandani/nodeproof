"""Runs the real evaluation offline and compares it with the published results."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.generate_eval import (
    MODEL,
    RECORDINGS,
    RESULTS,
    as_data,
    evaluate,
    evaluate_suggestions,
    prepare,
)
from evals.recorded import RecordedClient


def test_published_results_can_be_reproduced(tmp_path: Path) -> None:
    published = json.loads((RESULTS / f"generate-{MODEL}.json").read_text(encoding="utf-8"))
    client = RecordedClient(RECORDINGS / f"generate-{MODEL}.json", MODEL)
    items = prepare(tmp_path)
    with ThreadPoolExecutor(1) as pool:
        later = pool.submit(evaluate_suggestions, items, client)
        rows = as_data(evaluate([i for i in items if not i.live]))
        suggested = as_data(later.result())

    def short(data: list[dict[str, object]]) -> list[tuple[object, ...]]:
        return [(r["case"], r["checked_with"], r["checks"], r["verified"]) for r in data]

    offline = [r for r in published["by_hand"] if r["live_before"] is None]
    assert short(rows) == short(offline)
    assert all(r["verified"] for r in rows)
    assert short(suggested) == short(published["suggested"])
