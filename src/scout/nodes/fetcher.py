"""Fetcher node: model-driven Adzuna @tool calling + deduplication."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from scout.config import get_llm_with_fallback
from scout.state import JobPosting, ScoutState
from scout.tools.adzuna import make_adzuna_search_tool

FETCHER_SYSTEM_PROMPT = """You are executing a job-market data collection plan using the `search_adzuna_jobs` tool.
Follow the provided SearchPlan:
- Call `search_adzuna_jobs` using the plan's title_variants, location_query, country_code, and max_days_old.
- Start with page=1 and results_per_page=50 for the primary title variant.
- If `total_matching_in_adzuna` is larger than what you fetched and you haven't reached `target_postings`, fetch page 2 or try the other `title_variants`.
- Stop calling tools once you have reached `target_postings` (or exhausted variants/pages, or if an API error prevents further calls), and briefly summarize what was fetched."""


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def dedupe_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate job postings by Adzuna ID and normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_sigs: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for posting in postings:
        pid = posting.id.strip()
        sig = (
            _normalize_text(posting.title),
            _normalize_text(posting.company),
            _normalize_text(posting.location),
        )
        if pid and pid in seen_ids:
            continue
        if sig in seen_sigs:
            continue
        if pid:
            seen_ids.add(pid)
        seen_sigs.add(sig)
        unique.append(posting)

    return unique


def fetch_postings_node(state: ScoutState) -> dict:
    """Bind the Adzuna @tool to the LLM, let it decide tool calls, and deduplicate results."""
    plan = state.get("search_plan")
    if plan is None:
        return {
            "fetch_attempts": (state.get("fetch_attempts") or 0) + 1,
            "search_status_note": "No search plan available; skipped fetching.",
        }

    buffer: list[JobPosting] = list(state.get("raw_postings") or [])
    search_tool = make_adzuna_search_tool(buffer)
    llm_with_tools = get_llm_with_fallback().bind_tools([search_tool])

    messages: list[Any] = [
        SystemMessage(content=FETCHER_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Execute this SearchPlan:\n"
                f"- title_variants: {plan.title_variants}\n"
                f"- location_query: {plan.location_query!r}\n"
                f"- country_code: {plan.country_code!r}\n"
                f"- max_days_old: {plan.max_days_old}\n"
                f"- target_postings: {plan.target_postings}\n"
                f"- existing_postings_already_collected: {len(buffer)}"
            )
        ),
    ]

    api_errors: list[str] = []
    max_tool_turns = 6
    for _ in range(max_tool_turns):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            break

        for tc in tool_calls:
            args = tc.get("args") or {}
            tool_result = search_tool.invoke(args)
            try:
                parsed = json.loads(tool_result)
                if parsed.get("error"):
                    api_errors.append(str(parsed["error"]))
            except json.JSONDecodeError:
                pass
            messages.append(
                ToolMessage(content=tool_result, tool_call_id=tc["id"])
            )

        if len(dedupe_postings(buffer)) >= plan.target_postings:
            break

    deduped = dedupe_postings(buffer)
    attempt = (state.get("fetch_attempts") or 0) + 1

    notes: list[str] = []
    if state.get("search_status_note"):
        notes.append(state["search_status_note"])
    notes.append(f"Fetch cycle {attempt}: collected {len(deduped)} unique postings.")
    if api_errors:
        notes.append(f"API errors encountered: {'; '.join(dict.fromkeys(api_errors))}")

    return {
        "raw_postings": deduped,
        "fetch_attempts": attempt,
        "search_status_note": " | ".join(notes),
    }
