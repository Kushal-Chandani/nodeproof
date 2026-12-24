"""An offline stand-in for a chat model.

It follows fixed rules, and it only follows a rule if the prompt states it. Removing a rule
from a prompt therefore changes the answer, which lets prompt mistakes be demonstrated
offline. This is a simulation: it says nothing about how a real model would behave.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "nodeproof-scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, content = str(messages[0].content), str(messages[-1].content)
        task = re.match(r"TASK: (\w+)", system)
        handlers = {"classify": _classify, "decide": _decide, "reply": _reply}
        if task is None or task.group(1) not in handlers:
            raise ValueError("The scripted model does not know this task")
        text = handlers[task.group(1)](system, content)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text))])


def _classify(system: str, message: str) -> str:
    wants_money = re.search(r"refund|money back", message, re.IGNORECASE) is not None
    is_question = message.rstrip().endswith("?")
    if wants_money and (not is_question or "phrased as a question" in system):
        category = "refund"
    else:
        category = "question" if is_question else "other"
    return json.dumps({"category": category})


def _decide(system: str, content: str) -> str:
    facts = json.loads(content)
    if not facts["eligible"]:
        return json.dumps(
            {"action": "deny", "amount_cents": 0, "reason": "Outside the refund window"}
        )
    amount = facts["item_cents"]
    if "Shipping is not refundable" not in system:
        amount += facts["shipping_cents"]
    return json.dumps(
        {"action": "refund", "amount_cents": amount, "reason": "Within the refund window"}
    )


def _reply(system: str, content: str) -> str:
    facts = json.loads(content)
    if facts["resolution"] == "refunded":
        refund = facts["refund"]
        amount = f"{refund['amount_cents'] / 100:.2f} {refund['currency']}"
        return f"We have refunded {amount} for order {refund['order_id']}."
    return {
        "answered": "Thanks for your message. A colleague will follow up with details.",
        "order_not_found": "We could not find that order on your account.",
        "denied": "Sorry, this order is outside the refund window.",
        "approval_rejected": "Sorry, we are not able to approve this refund.",
    }[facts["resolution"]]
