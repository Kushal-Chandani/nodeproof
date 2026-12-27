from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from nodeproof.config import openai_api_key
from nodeproof.diagnose.correct import CorrectionReply
from nodeproof.diagnose.rank import Ranking
from nodeproof.errors import NodeproofError
from nodeproof.generate.propose import Proposal
from nodeproof.llm.base import BudgetExceededError, CallBudget, ModelError
from nodeproof.llm.openai import OpenAIClient, _requested_wait, strict
from nodeproof.signals.judge import JudgeReply

GOOD = SimpleNamespace(
    status="completed",
    output_text="{}",
    usage=SimpleNamespace(input_tokens=5, output_tokens=2),
)


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str = "",
        retry_after: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code, self.code = status_code, code
        headers = {"retry-after": retry_after} if retry_after else {}
        self.response = SimpleNamespace(headers=headers)


class FakeSdk:
    def __init__(self, *results: Any) -> None:
        self.results, self.requests = list(results), []
        self.responses = self

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def client(sdk: FakeSdk, limit: int = 10) -> tuple[OpenAIClient, list[float]]:
    waits: list[float] = []
    made = OpenAIClient(
        "key-value", "m", budget=CallBudget(limit), sdk_client=sdk, sleep=waits.append
    )
    return made, waits


def test_request_asks_openai_not_to_store_it() -> None:
    sdk = FakeSdk(GOOD)
    reply = client(sdk)[0].generate("system", "prompt", {"type": "object"})
    assert (reply.input_tokens, reply.output_tokens) == (5, 2)
    assert sdk.requests[0]["store"] is False
    assert sdk.requests[0]["text"]["format"]["schema"] == {"type": "object"}
    assert sdk.requests[0]["text"]["format"]["strict"] is True


@pytest.mark.parametrize("reply_type", [JudgeReply, Ranking, CorrectionReply, Proposal])
def test_schemas_meet_the_rules_of_strict_mode(reply_type: type[BaseModel]) -> None:
    def check(part: Any) -> None:
        if isinstance(part, dict):
            assert "default" not in part
            if part.get("type") == "object":
                assert part["additionalProperties"] is False
                assert part["required"] == list(part["properties"])
        for inner in part.values() if isinstance(part, dict) else part:
            if isinstance(inner, (dict, list)):
                check(inner)

    check(strict(reply_type.model_json_schema()))


def test_a_field_may_share_its_name_with_a_keyword() -> None:
    made = strict({"type": "object", "properties": {"default": {"type": "string", "default": ""}}})
    assert made["properties"] == {"default": {"type": "string"}}
    assert made["required"] == ["default"]


def test_short_limits_are_retried_after_the_requested_wait() -> None:
    made, waits = client(FakeSdk(ApiError(429, "Please try again in 12.5s"), ApiError(503), GOOD))
    assert made.generate("", "", {}).text == "{}"
    assert waits[0] == 12.5
    assert len(waits) == 2


@pytest.mark.parametrize(
    "error",
    [
        ApiError(429, "Rate limit reached: Limit 200, Used 200. Please try again in 8h37m33s"),
        ApiError(429, "Rate limit reached: Limit 200, Used 200.", retry_after="31053"),
    ],
    ids=["message", "header"],
)
def test_a_daily_limit_fails_at_once(error: ApiError) -> None:
    sdk = FakeSdk(error)
    made, waits = client(sdk)
    with pytest.raises(ModelError, match="Limit 200"):
        made.generate("", "", {})
    assert waits == []
    assert len(sdk.requests) == 1


def test_an_account_without_credit_fails_at_once() -> None:
    sdk = FakeSdk(ApiError(429, "You exceeded your current quota", code="insufficient_quota"))
    with pytest.raises(ModelError, match="no credit left"):
        client(sdk)[0].generate("", "", {})
    assert len(sdk.requests) == 1


@pytest.mark.parametrize(("text", "seconds"), [("6m0s", 360.0), ("20ms", 0.02), ("1.5s", 1.5)])
def test_waits_in_messages_are_understood(text: str, seconds: float) -> None:
    assert _requested_wait(ApiError(429, f"Please try again in {text}.")) == seconds


def test_an_unfinished_answer_is_an_error() -> None:
    cut_off = SimpleNamespace(status="incomplete", output_text='{"a', usage=None)
    with pytest.raises(ModelError, match="incomplete"):
        client(FakeSdk(cut_off))[0].generate("", "", {})


def test_retries_count_against_the_budget() -> None:
    sdk = FakeSdk(ApiError(500), ApiError(500), GOOD)
    with pytest.raises(BudgetExceededError):
        client(sdk, limit=2)[0].generate("", "", {})
    assert len(sdk.requests) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_errors_do_not_show_the_key(code: int) -> None:
    with pytest.raises(ModelError) as caught:
        client(FakeSdk(ApiError(code, "bad key-value")))[0].generate("", "", {})
    assert "key-value" not in str(caught.value)


def test_real_sdk_client_has_its_own_retries_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: seen.update(kwargs))
    OpenAIClient("k", "m", budget=CallBudget(1))
    assert seen["max_retries"] == 0


def test_key_comes_from_environment_then_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(NodeproofError, match=r"\.env\.example"):
        openai_api_key(tmp_path)
    (tmp_path / ".env").write_text("OTHER=1\nexport OPENAI_API_KEY='from-file'\n")
    assert openai_api_key(tmp_path) == "from-file"
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert openai_api_key(tmp_path) == "from-env"


def test_example_env_file_holds_no_key() -> None:
    text = (Path(__file__).parents[1] / ".env.example").read_text(encoding="utf-8")
    assert [line for line in text.splitlines() if line and not line.startswith("#")] == [
        "OPENAI_API_KEY="
    ]
