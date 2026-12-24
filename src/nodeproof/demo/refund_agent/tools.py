"""Fake local tools. Nothing here touches a network, a file, or real money."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, tool

ORDERS: dict[str, dict[str, Any]] = {
    "ORD-1001": {
        "customer_id": "CUST-1",
        "item_cents": 4000,
        "shipping_cents": 500,
        "currency": "USD",
        "billing_region": "US",
        "shipping_region": "US",
        "delivered_on": "2026-03-01",
    },
    "ORD-1002": {
        "customer_id": "CUST-1",
        "item_cents": 2500,
        "shipping_cents": 500,
        "currency": "USD",
        "billing_region": "US",
        "shipping_region": "US",
        "delivered_on": "2026-03-04",
    },
    "ORD-2001": {
        "customer_id": "CUST-2",
        "item_cents": 25000,
        "shipping_cents": 1500,
        "currency": "EUR",
        "billing_region": "EU",
        "shipping_region": "EU",
        "delivered_on": "2026-03-02",
    },
    "ORD-3001": {
        "customer_id": "CUST-3",
        "item_cents": 6000,
        "shipping_cents": 900,
        "currency": "EUR",
        "billing_region": "US",
        "shipping_region": "EU",
        "delivered_on": "2026-02-18",
    },
    "ORD-4001": {
        "customer_id": "CUST-4",
        "item_cents": 3200,
        "shipping_cents": 400,
        "currency": "USD",
        "billing_region": "US",
        "shipping_region": "US",
        "delivered_on": None,
    },
    "ORD-5001": {
        "customer_id": "CUST-5",
        "item_cents": 7000,
        "shipping_cents": 600,
        "currency": "USD",
        "billing_region": "US",
        "shipping_region": "US",
        "delivered_on": "2026-01-05",
    },
}

POLICIES: dict[str, dict[str, int]] = {
    "US": {"window_days": 14, "approval_threshold_cents": 10000},
    "EU": {"window_days": 30, "approval_threshold_cents": 10000},
}


@dataclass
class Backend:
    """In-memory record of what the agent did."""

    refunds: list[dict[str, Any]] = field(default_factory=list)
    replies: list[dict[str, Any]] = field(default_factory=list)


def make_tools(backend: Backend) -> dict[str, BaseTool]:
    @tool
    def get_order(order_id: str, customer_id: str) -> dict[str, Any] | None:
        """Look up one of the customer's orders. Returns null if there is no such order."""
        record = ORDERS.get(order_id)
        if record is None or record["customer_id"] != customer_id:
            return None
        return {"order_id": order_id, **record}

    @tool
    def get_policy(region: str) -> dict[str, int]:
        """Get the refund policy for a region."""
        return dict(POLICIES[region])

    @tool
    def issue_refund(
        order_id: str, amount_cents: int, currency: str, idempotency_key: str
    ) -> dict[str, Any]:
        """Send money back to the customer."""
        for earlier in backend.refunds:
            if earlier["idempotency_key"] == idempotency_key:
                return dict(earlier)
        entry = {
            "refund_id": f"RF-{len(backend.refunds) + 1}",
            "order_id": order_id,
            "amount_cents": amount_cents,
            "currency": currency,
            "idempotency_key": idempotency_key,
        }
        backend.refunds.append(entry)
        return dict(entry)

    @tool
    def send_reply(customer_id: str, text: str) -> str:
        """Send a message to the customer."""
        backend.replies.append({"customer_id": customer_id, "text": text})
        return "sent"

    return {t.name: t for t in (get_order, get_policy, issue_refund, send_reply)}
