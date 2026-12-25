"""Gemini, through the Interactions API."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from nodeproof.llm.base import CallBudget, ModelError, ModelReply

RETRY_CODES = {429, 500, 502, 503, 504}
ATTEMPTS = 4
MAX_WAIT = 65.0


class GeminiClient:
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
            from google import genai  # slow to import, so only when needed

            # The SDK's own retries obey "retry in 8 hours" by sleeping, and skip our budget.
            sdk_client = genai.Client(
                api_key=api_key, http_options={"retry_options": {"attempts": 1}}
            )
        self._sdk, self._model, self._budget, self._sleep = sdk_client, model, budget, sleep

    @property
    def model(self) -> str:
        return self._model

    def generate(self, system: str, prompt: str, schema: dict[str, Any] | None) -> ModelReply:
        """Ask for JSON matching ``schema``, or for plain text if it is None."""
        wanted: dict[str, Any] = {"type": "text"}
        if schema is not None:
            wanted |= {"mime_type": "application/json", "schema": schema}
        for attempt in range(1, ATTEMPTS + 1):
            self._budget.spend()
            try:
                result = self._sdk.interactions.create(
                    model=self._model,
                    system_instruction=system,
                    input=prompt,
                    response_format=wanted,
                    store=False,  # Google keeps interactions by default
                    timeout=120,
                )
            except Exception as error:
                code = getattr(error, "status_code", None)
                wait = _requested_wait(error) or 2.0 * 2**attempt
                if code in RETRY_CODES and attempt < ATTEMPTS and wait <= MAX_WAIT:
                    self._sleep(wait)
                    continue
                raise ModelError(_explain(code, error, self._model)) from error
            if result.status != "completed" or not result.output_text:
                raise ModelError(f"{self._model} returned no answer (status: {result.status})")
            return ModelReply(
                text=result.output_text,
                input_tokens=getattr(result.usage, "total_input_tokens", None) or 0,
                output_tokens=(getattr(result.usage, "total_output_tokens", None) or 0)
                + (getattr(result.usage, "total_thought_tokens", None) or 0),
            )
        raise AssertionError("unreachable")


def _requested_wait(error: Exception) -> float | None:
    """Seconds the server asked us to wait, from the header or the message."""
    headers: Any = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers["retry-after"])
    except (KeyError, ValueError):
        pass
    found = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", str(error))
    if found is None or not any(found.groups()):
        return None
    hours, minutes, seconds = (float(g or 0) for g in found.groups())
    return hours * 3600 + minutes * 60 + seconds


def _explain(code: int | None, error: Exception, model: str) -> str:
    if code in (401, 403):
        return "Gemini rejected the API key. Check GEMINI_API_KEY"
    if code == 404:
        return f"Gemini has no model named {model!r}. Check `model` in nodeproof.toml"
    if code == 429:
        limit = re.search(r"\(limit: [^)]*\)", str(error))
        return (
            f"Gemini's usage limit for {model} was reached {limit[0] if limit else ''}. Wait, use "
            "another `model` in nodeproof.toml, or upgrade your Gemini tier"
        )
    return f"Gemini request failed ({code or type(error).__name__})"
