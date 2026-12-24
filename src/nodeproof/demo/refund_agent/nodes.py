"""The seven nodes of the refund agent."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command, interrupt

from . import prompts
from .state import RefundState


def requested_order_id(message: str) -> str | None:
    """Return the order the customer wants refunded, or the first one mentioned."""
    asked = re.search(r"(?:refund|money back)\b[^.?!]*?(ORD-\d+)", message, re.IGNORECASE)
    if asked:
        return asked.group(1)
    mentioned = re.search(r"ORD-\d+", message)
    return mentioned.group(0) if mentioned else None


class RefundNodes:
    def __init__(self, model: BaseChatModel, tools: dict[str, BaseTool]) -> None:
        self.model = model
        self.tools = tools

    def _ask(self, system: str, content: str) -> str:
        answer = self.model.invoke([SystemMessage(system), HumanMessage(content)])
        return str(answer.content)

    def classify(self, state: RefundState) -> dict[str, Any]:
        answer = json.loads(self._ask(prompts.CLASSIFY, state["message"]))
        return {
            "category": answer["category"],
            "order_id": requested_order_id(state["message"]),
        }

    def lookup_order(self, state: RefundState) -> dict[str, Any]:
        record = self.tools["get_order"].invoke(
            {"order_id": state["order_id"] or "", "customer_id": state["customer_id"]}
        )
        if record is None:
            return {"order": None}
        return {
            "order": {
                "order_id": record["order_id"],
                "item_cents": record["item_cents"],
                "shipping_cents": record["shipping_cents"],
                "currency": record["currency"],
                "billing_region": record["billing_region"],
                "shipping_region": record["shipping_region"],
                "delivered_on": record["delivered_on"],
            }
        }

    def check_policy(self, state: RefundState) -> dict[str, Any]:
        order = state["order"]
        assert order is not None
        rules = self.tools["get_policy"].invoke({"region": order["shipping_region"]})
        delivered_on = order["delivered_on"]
        if delivered_on is None:
            eligible = True
        else:
            age = date.fromisoformat(state["today"]) - date.fromisoformat(delivered_on)
            eligible = age.days <= rules["window_days"]
        return {"policy": {**rules, "eligible": eligible}}

    def decide(self, state: RefundState) -> Command[Literal["approval", "issue_refund", "reply"]]:
        order = state["order"]
        assert order is not None
        facts = {
            "eligible": state["policy"]["eligible"],
            "item_cents": order["item_cents"],
            "shipping_cents": order["shipping_cents"],
        }
        decision = json.loads(self._ask(prompts.DECIDE, json.dumps(facts)))
        goto: Literal["approval", "issue_refund", "reply"]
        if decision["action"] != "refund":
            goto = "reply"
        elif decision["amount_cents"] > state["policy"]["approval_threshold_cents"]:
            goto = "approval"
        else:
            goto = "issue_refund"
        return Command(update={"decision": decision}, goto=goto)

    def approval(self, state: RefundState) -> dict[str, Any]:
        proposed = state["decision"]["amount_cents"]
        answer = interrupt({"question": "Approve this refund?", "amount_cents": proposed})
        return {
            "approval": {
                "approved": answer["approved"],
                "amount_cents": answer.get("amount_cents", proposed),
            }
        }

    def issue_refund(self, state: RefundState) -> dict[str, Any]:
        order = state["order"]
        assert order is not None
        approval = state.get("approval", {})
        refund = self.tools["issue_refund"].invoke(
            {
                "order_id": order["order_id"],
                "amount_cents": approval.get("amount_cents", state["decision"]["amount_cents"]),
                "currency": order["currency"],
                "idempotency_key": state["ticket_id"],
            }
        )
        return {"refund": refund}

    def reply(self, state: RefundState) -> dict[str, Any]:
        if state["category"] != "refund":
            resolution = "answered"
        elif state.get("refund"):
            resolution = "refunded"
        elif not state.get("order"):
            resolution = "order_not_found"
        elif state["decision"]["action"] == "deny":
            resolution = "denied"
        else:
            resolution = "approval_rejected"
        facts = {"resolution": resolution, "refund": state.get("refund")}
        text = self._ask(prompts.REPLY, json.dumps(facts))
        self.tools["send_reply"].invoke({"customer_id": state["customer_id"], "text": text})
        return {"resolution": resolution, "reply": text}
