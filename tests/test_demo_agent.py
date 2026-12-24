"""Ordinary behaviour of the correct agent, beyond the planted scenarios."""

from __future__ import annotations

from typing import Any

import pytest

from nodeproof.demo.cases import Outcome, Refund, Scenario
from nodeproof.demo.refund_agent.graph import build_graph
from nodeproof.demo.refund_agent.tools import Backend, make_tools
from nodeproof.demo.runner import RunResult, run_scenario


def run(customer: str, message: str, approval: dict[str, Any] | None = None) -> RunResult:
    return run_scenario(
        build_graph,
        Scenario(
            input={
                "ticket_id": "T-1",
                "customer_id": customer,
                "message": message,
                "today": "2026-03-10",
            },
            approval=approval,
            expected=Outcome(resolution=None, refunds=[], approvals_requested=0),
        ),
    )


@pytest.mark.parametrize(
    ("customer", "message", "resolution"),
    [
        ("CUST-1", "When do you open on Sunday?", "answered"),
        ("CUST-1", "Please refund ORD-9999.", "order_not_found"),
        ("CUST-1", "Please refund my order.", "order_not_found"),
        ("CUST-1", "Please refund ORD-2001.", "order_not_found"),  # someone else's order
        ("CUST-5", "Please refund ORD-5001.", "denied"),
    ],
)
def test_no_money_is_sent(customer: str, message: str, resolution: str) -> None:
    result = run(customer, message)
    assert result.exception is None
    assert result.outcome.resolution == resolution
    assert result.outcome.refunds == []


def test_large_refund_waits_for_approval() -> None:
    result = run("CUST-2", "Please refund ORD-2001.")
    assert result.outcome.approvals_requested == 1
    assert result.outcome.refunds == []
    assert result.outcome.resolution is None


def test_approved_refund_is_sent_once() -> None:
    result = run("CUST-2", "Please refund ORD-2001.", {"approved": True})
    assert result.outcome.refunds == [Refund(order_id="ORD-2001", amount_cents=25000)]
    assert result.path == [
        "classify",
        "lookup_order",
        "check_policy",
        "decide",
        "approval",
        "issue_refund",
        "reply",
    ]


def test_repeated_refund_call_does_not_pay_twice() -> None:
    backend = Backend()
    call = {
        "order_id": "ORD-1001",
        "amount_cents": 4000,
        "currency": "USD",
        "idempotency_key": "T-1",
    }
    issue = make_tools(backend)["issue_refund"]
    assert issue.invoke(call) == issue.invoke(call)
    assert len(backend.refunds) == 1
