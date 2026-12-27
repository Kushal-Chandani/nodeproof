"""The published judge numbers must follow from the model's saved replies, recomputed offline."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from evals.judge_eval import RECORDINGS, RESULTS, Sample, build_samples, evaluate, results
from evals.recorded import RecordedClient
from nodeproof.llm.base import ModelError


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory) -> list[Sample]:
    return build_samples(tmp_path_factory.mktemp("samples"))


def test_sample_mix(samples: list[Sample]) -> None:
    assert Counter(s.truth for s in samples) == {"silent": 8, "crash": 2, "good": 16}


def test_at_least_one_model_has_results() -> None:
    assert list(RESULTS.glob("judge-*.json"))


@pytest.mark.parametrize("path", sorted(RESULTS.glob("judge-*.json")), ids=lambda p: p.stem)
def test_published_results_match_the_saved_replies(path: Path, samples: list[Sample]) -> None:
    published = json.loads(path.read_text(encoding="utf-8"))
    client = RecordedClient(RECORDINGS / path.name, published["model"])
    assert results(published["model"], evaluate(client, samples)) == published


def test_a_changed_prompt_is_not_silently_scored(samples: list[Sample], tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="needs a new live run"):
        evaluate(RecordedClient(tmp_path / "none.json", "m"), samples[:1])
