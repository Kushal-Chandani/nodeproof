from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nodeproof.config import gemini_api_key
from nodeproof.errors import NodeproofError
from nodeproof.llm.base import BudgetExceededError, CallBudget, ModelError
from nodeproof.llm.gemini import GeminiClient

GOOD = SimpleNamespace(
    status="completed",
    output_text="{}",
    usage=SimpleNamespace(total_input_tokens=5, total_output_tokens=2, total_thought_tokens=None),
)


class ApiError(Exception):
    def __init__(self, status_code: int, message: str = "", retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        headers = {"retry-after": retry_after} if retry_after else {}
        self.response = SimpleNamespace(headers=headers)


class FakeSdk:
    def __init__(self, *results: Any) -> None:
        self.results, self.requests = list(results), []
        self.interactions = self

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def client(sdk: FakeSdk, limit: int = 10) -> tuple[GeminiClient, list[float]]:
    waits: list[float] = []
    made = GeminiClient(
        "key-value", "m", budget=CallBudget(limit), sdk_client=sdk, sleep=waits.append
    )
    return made, waits


def test_request_asks_google_not_to_store_it() -> None:
    sdk = FakeSdk(GOOD)
    reply = client(sdk)[0].generate("system", "prompt", {"type": "object"})
    assert (reply.input_tokens, reply.output_tokens) == (5, 2)
    assert sdk.requests[0]["store"] is False
    assert sdk.requests[0]["response_format"]["schema"] == {"type": "object"}


def test_short_limits_are_retried_after_the_requested_wait() -> None:
    made, waits = client(FakeSdk(ApiError(429, "Please retry in 12.5s"), ApiError(503), GOOD))
    assert made.generate("", "", {}).text == "{}"
    assert waits[0] == 12.5
    assert len(waits) == 2


@pytest.mark.parametrize(
    "error",
    [
        ApiError(429, "exceeded (limit: 20 requests per day). Please retry in 8h37m33s"),
        ApiError(429, "exceeded (limit: 20 requests per day)", retry_after="31053"),
    ],
    ids=["message", "header"],
)
def test_a_daily_limit_fails_at_once(error: ApiError) -> None:
    sdk = FakeSdk(error)
    made, waits = client(sdk)
    with pytest.raises(ModelError, match="20 requests per day"):
        made.generate("", "", {})
    assert waits == []
    assert len(sdk.requests) == 1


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
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: seen.update(kwargs))
    GeminiClient("k", "m", budget=CallBudget(1))
    assert seen["http_options"] == {"retry_options": {"attempts": 1}}


def test_key_comes_from_environment_then_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(NodeproofError, match=r"\.env\.example"):
        gemini_api_key(tmp_path)
    (tmp_path / ".env").write_text("OTHER=1\nexport GEMINI_API_KEY='from-file'\n")
    assert gemini_api_key(tmp_path) == "from-file"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert gemini_api_key(tmp_path) == "from-env"


def test_example_env_file_holds_no_key() -> None:
    text = (Path(__file__).parents[1] / ".env.example").read_text(encoding="utf-8")
    assert [line for line in text.splitlines() if line and not line.startswith("#")] == [
        "GEMINI_API_KEY="
    ]
