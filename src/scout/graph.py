"""LangGraph StateGraph wiring, conditional routing, and MemorySaver checkpointer."""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout.config import MAX_FETCH_RETRIES, MIN_RELEVANT_POSTINGS
from scout.nodes.analyser import analyse_node
from scout.nodes.clarify import clarify_node
from scout.nodes.fetcher import fetch_postings_node
from scout.nodes.intake import intake_node
from scout.nodes.planner import broaden_search_node, plan_search_node
from scout.nodes.writer import write_brief_node
from scout.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Conditional Edge 1: pause for clarification if ambiguous, else go straight to planning."""
    if state.get("is_request_clear"):
        return "plan_search"
    return "clarify"


def route_after_clarify(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Route back to clarify once if answer was totally vague, otherwise proceed to planning."""
    if state.get("is_request_clear"):
        return "plan_search"
    return "clarify"


def route_after_fetch(state: ScoutState) -> Literal["broaden_search", "analyse"]:
    """Conditional Edge 2: broaden and retry at most MAX_FETCH_RETRIES (2) times if too few postings."""
    postings = state.get("raw_postings") or []
    attempts = state.get("fetch_attempts") or 0

    if len(postings) < MIN_RELEVANT_POSTINGS and attempts <= MAX_FETCH_RETRIES:
        return "broaden_search"
    return "analyse"


def build_graph(checkpointer: MemorySaver | None = None):
    """Compile the Talent Market Scout StateGraph with MemorySaver for HITL resume."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse", analyse_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "analyse": "analyse"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse", "write_brief")
    builder.add_edge("write_brief", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)
