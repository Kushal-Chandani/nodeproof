"""Lets the demo agent use real Gemini, for tests of prompt mistakes."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from nodeproof.config import gemini_api_key
from nodeproof.demo.scripted_model import ScriptedModel
from nodeproof.llm.base import CallBudget
from nodeproof.llm.gemini import GeminiClient


class GeminiChat(BaseChatModel):
    model: str = "gemini-3.5-flash-lite"

    @property
    def _llm_type(self) -> str:
        return "nodeproof-gemini"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        folder = Path(os.environ.get("NODEPROOF_DEMO_KEY_FOLDER", "."))
        client = GeminiClient(gemini_api_key(folder), self.model, budget=CallBudget(4))
        system, content = str(messages[0].content), str(messages[-1].content)
        text = client.generate(system, content, None).text
        fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.DOTALL)
        text = fenced.group(1) if fenced else text
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])


def default_model() -> BaseChatModel:
    """The scripted model, unless a live test is running."""
    return GeminiChat() if os.environ.get("NODEPROOF_LIVE") else ScriptedModel()
