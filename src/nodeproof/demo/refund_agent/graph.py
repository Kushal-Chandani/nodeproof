"""Wires the refund agent together. Returns an uncompiled graph."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .nodes import RefundNodes
from .state import RefundState
from .tools import Backend, make_tools


def route_after_classify(state: RefundState) -> Literal["lookup_order", "reply"]:
    return "lookup_order" if state["category"] == "refund" else "reply"


def route_after_lookup(state: RefundState) -> Literal["check_policy", "reply"]:
    return "check_policy" if state["order"] else "reply"


def route_after_approval(state: RefundState) -> Literal["issue_refund", "reply"]:
    return "issue_refund" if state["approval"]["approved"] else "reply"


def build_graph(
    model: BaseChatModel | None = None, backend: Backend | None = None
) -> StateGraph[RefundState, Any, RefundState, RefundState]:
    if model is None:
        from nodeproof.demo.scripted_model import ScriptedModel

        model = ScriptedModel()
    nodes = RefundNodes(model, make_tools(backend if backend is not None else Backend()))

    graph = StateGraph(RefundState)
    graph.add_node("classify", nodes.classify)
    graph.add_node("lookup_order", nodes.lookup_order)
    graph.add_node("check_policy", nodes.check_policy)
    graph.add_node("decide", nodes.decide)
    graph.add_node("approval", nodes.approval)
    graph.add_node("issue_refund", nodes.issue_refund)
    graph.add_node("reply", nodes.reply)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route_after_classify)
    graph.add_conditional_edges("lookup_order", route_after_lookup)
    graph.add_edge("check_policy", "decide")
    graph.add_conditional_edges("approval", route_after_approval)
    graph.add_edge("issue_refund", "reply")
    graph.add_edge("reply", END)
    return graph
