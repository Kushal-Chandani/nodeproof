"""Shared state for the refund agent. All money is in integer cents."""

from __future__ import annotations

from typing import Any, TypedDict


class RefundState(TypedDict, total=False):
    ticket_id: str
    customer_id: str
    message: str
    today: str
    category: str
    order_id: str | None
    order: dict[str, Any] | None
    policy: dict[str, Any]
    decision: dict[str, Any]
    approval: dict[str, Any]
    refund: dict[str, Any]
    resolution: str
    reply: str
