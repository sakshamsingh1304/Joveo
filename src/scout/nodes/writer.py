"""Brief writer node (Day 1 placeholder; full structured Pydantic brief in Day 2)."""

from __future__ import annotations

from scout.state import (
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    MarketRecommendations,
    RunNotes,
    ScoutState,
)


def write_brief_node(state: ScoutState) -> dict:
    """Day 1 stub that packages fetched counts into a valid MarketBrief."""
    postings = state.get("raw_postings") or []
    role = state.get("role", "Unknown")
    location = state.get("location", "Unknown")

    brief = MarketBrief(
        role=role,
        location=location,
        summary=(
            f"Day 1 skeleton run for {role} in {location}: collected {len(postings)} unique postings."
        ),
        insights=[
            MarketInsight(
                finding=f"Fetched {len(postings)} unique postings across {state.get('fetch_attempts', 0)} fetch cycle(s).",
                confidence="Low" if len(postings) < 10 else "Medium",
                supporting_postings=len(postings),
                confidence_reason="Day 1 skeleton check before full batched analysis.",
            )
        ],
        recommendations=MarketRecommendations(
            suggested_job_title=role,
            salary_band="Pending Day 2 salary analysis",
            top_skills_for_jd=["Pending Day 2 skill extraction"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Day 1 skeleton placeholder pending full market analysis.",
        ),
        run_notes=RunNotes(
            qa_history=state.get("qa_history") or [],
            postings_fetched=len(postings),
            postings_analysed=len(postings),
            fetch_attempts=state.get("fetch_attempts") or 0,
            assumptions=state.get("assumptions") or [],
            api_notes=state.get("search_status_note") or "",
        ),
    )
    return {"brief": brief}
