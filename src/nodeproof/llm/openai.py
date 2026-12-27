"""OpenAI, through the Responses API."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from nodeproof.llm.base import CallBudget, ModelError, ModelReply

RETRY_CODES = {429, 500, 502, 503, 504}
ATTEMPTS = 4
MAX_WAIT = 65.0
NO_CREDIT = "insufficient_quota"


class OpenAIClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        budget: CallBudget,
        sdk_client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if sdk_client is None:
            import openai  # slow to import, so only when needed

            # The SDK's own retries would skip our budget.
            sdk_client = openai.OpenAI(api_key=api_key, max_retries=0)
        self._sdk, self._model, self._budget, self._sleep = sdk_client, model, budget, sleep

    @property
    def model(self) -> str:
        return self._model

    def generate(self, system: str, prompt: str, schema: dict[str, Any] | None) -> ModelReply:
        """Ask for JSON matching ``schema``, or for plain text if it is None."""
        wanted: dict[str, Any] = {"type": "text"}
        if schema is not None:
            wanted = {
                "type": "json_schema",
                "name": "reply",
                "strict": True,
                "schema": strict(schema),
            }
        for attempt in range(1, ATTEMPTS + 1):
            self._budget.spend()
            try:
                result = self._sdk.responses.create(
                    model=self._model,
                    instructions=system,
                    input=prompt,
                    text={"format": wanted},
                    store=False,  # OpenAI keeps responses by default
                    timeout=120,
                )
            except Exception as error:
                code = getattr(error, "status_code", None)
                wait = _requested_wait(error) or 2.0 * 2**attempt
                can_retry = code in RETRY_CODES and getattr(error, "code", None) != NO_CREDIT
                if can_retry and attempt < ATTEMPTS and wait <= MAX_WAIT:
                    self._sleep(wait)
                    continue
                raise ModelError(_explain(code, error, self._model)) from error
            if result.status != "completed" or not result.output_text:
                raise ModelError(f"{self._model} returned no answer (status: {result.status})")
            return ModelReply(
                text=result.output_text,
                input_tokens=getattr(result.usage, "input_tokens", None) or 0,
                output_tokens=getattr(result.usage, "output_tokens", None) or 0,
            )
        raise AssertionError("unreachable")


def strict(schema: Any) -> Any:
    """The schema as OpenAI's strict mode needs it: every field required, and no others."""
    if isinstance(schema, list):
        return [strict(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    made = {key: strict(value) for key, value in schema.items() if key != "default"}
    if isinstance(schema.get("properties"), dict):
        # Field names are not keywords, so a field called "default" must stay.
        made["properties"] = {k: strict(v) for k, v in schema["properties"].items()}
        made |= {"required": list(schema["properties"]), "additionalProperties": False}
    return made


def _requested_wait(error: Exception) -> float | None:
    """Seconds the server asked us to wait, from the header or the message."""
    headers: Any = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers["retry-after"])
    except (KeyError, ValueError):
        pass
    pattern = r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?"
    found = re.search(pattern, str(error))
    if found is None or not any(found.groups()):
        return None
    hours, minutes, seconds, thousandths = (float(g or 0) for g in found.groups())
    return hours * 3600 + minutes * 60 + seconds + thousandths / 1000


def _explain(code: int | None, error: Exception, model: str) -> str:
    if code in (401, 403):
        return "OpenAI rejected the API key. Check OPENAI_API_KEY, and that it may use this model"
    if code == 404:
        return f"OpenAI has no model named {model!r} for this key. Check `model` in nodeproof.toml"
    if getattr(error, "code", None) == NO_CREDIT:
        return "The OpenAI account has no credit left. Check its plan and billing"
    if code == 429:
        limit = re.search(r"Limit:? [\d,]+", str(error))
        return (
            f"OpenAI's rate limit for {model} was reached{f' ({limit[0]})' if limit else ''}. "
            "Wait, or use another `model` in nodeproof.toml"
        )
    return f"OpenAI request failed ({code or type(error).__name__})"
