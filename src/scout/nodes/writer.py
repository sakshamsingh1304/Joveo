"""Structured Pydantic brief writer and client-ready Markdown renderer."""

from __future__ import annotations

from typing import Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from scout.config import (
    CONFIDENCE_HIGH_POSTINGS,
    CONFIDENCE_HIGH_SALARY,
    CONFIDENCE_MEDIUM_POSTINGS,
    CONFIDENCE_MEDIUM_SALARY,
    MIN_RELEVANT_POSTINGS,
    get_structured_llm,
)
from scout.state import (
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    MarketMetrics,
    MarketRecommendations,
    RunNotes,
    ScoutState,
)


class MarketBriefDraft(BaseModel):
    """LLM-authored portion of the brief; RunNotes are attached deterministically in Python."""

    summary: str = Field(
        description="2-3 crisp sentences summarizing open demand, pay, skills, and hiring difficulty."
    )
    insights: list[MarketInsight] = Field(
        min_length=3,
        max_length=6,
        description="Evidence-backed findings across volume/demand, compensation, and skills.",
    )
    recommendations: MarketRecommendations
    hiring_outlook: HiringOutlook


WRITER_SYSTEM_PROMPT = """You are a senior talent market advisor writing a client-ready brief for a Joveo Customer Success Manager.
STRICT GROUNDING RULES:
- Every number (posting counts, percentages, salary figures, skill frequencies) MUST come verbatim from the supplied MarketMetrics JSON. NEVER invent or extrapolate numbers.
- Write a 2-3 sentence summary on the market for this role and location.
- Provide 3 to 5 insights covering (1) Demand & volume, (2) Compensation, and (3) Top skills, plus employer concentration if notable.
- For each insight, set supporting_postings to the exact relevant_count (or disclosed_pay_count for pay insights) and assign confidence using ONLY these thresholds:
  * Volume / demand / skills insights (based on relevant_count):
    - High: >= 30 postings
    - Medium: 10-29 postings
    - Low: < 10 postings
  * Compensation insights (based on disclosed_pay_count):
    - High: >= 15 postings disclosing pay
    - Medium: 5-14 postings disclosing pay
    - Low: < 5 postings disclosing pay
- If disclosed_pay_count is 0, state honestly that pay transparency is too low to recommend a data-backed band and suggest confirming budget directly with the client.
- Choose hiring_outlook.rating as exactly one of: "Favourable", "Competitive", or "Hard to fill", with a one-line evidence-backed reason."""


def confidence_for_count(
    count: int, kind: Literal["volume", "salary"] = "volume"
) -> tuple[Literal["High", "Medium", "Low"], str]:
    """Deterministically map sample size to High / Medium / Low confidence and reason."""
    if kind == "salary":
        if count >= CONFIDENCE_HIGH_SALARY:
            return "High", f"{count} postings disclosed salary (>= {CONFIDENCE_HIGH_SALARY} threshold)."
        if count >= CONFIDENCE_MEDIUM_SALARY:
            return "Medium", f"{count} postings disclosed salary ({CONFIDENCE_MEDIUM_SALARY}-{CONFIDENCE_HIGH_SALARY - 1} partial evidence band)."
        return "Low", f"Only {count} postings disclosed salary (< {CONFIDENCE_MEDIUM_SALARY} threshold; directional only)."

    if count >= CONFIDENCE_HIGH_POSTINGS:
        return "High", f"{count} relevant postings analysed (>= {CONFIDENCE_HIGH_POSTINGS} threshold)."
    if count >= CONFIDENCE_MEDIUM_POSTINGS:
        return "Medium", f"{count} relevant postings analysed ({CONFIDENCE_MEDIUM_POSTINGS}-{CONFIDENCE_HIGH_POSTINGS - 1} moderate sample band)."
    return "Low", f"Only {count} relevant postings analysed (< {CONFIDENCE_MEDIUM_POSTINGS} threshold; directional only)."


def _enforce_insight_confidence(
    insights: list[MarketInsight], metrics: MarketMetrics
) -> list[MarketInsight]:
    """Guardrail ensuring insight confidence tags strictly match our code thresholds."""
    checked: list[MarketInsight] = []
    for ins in insights:
        text_lower = ins.finding.lower()
        is_pay = any(
            kw in text_lower
            for kw in ("salary", "pay", "compensation", "median", "disclos", "band", "iqr")
        )
        expected_count = metrics.disclosed_pay_count if is_pay else metrics.relevant_count
        supporting = ins.supporting_postings if ins.supporting_postings <= expected_count else expected_count
        if supporting == 0 and expected_count > 0:
            supporting = expected_count

        conf, reason = confidence_for_count(
            supporting, kind="salary" if is_pay else "volume"
        )
        checked.append(
            MarketInsight(
                finding=ins.finding,
                confidence=conf,
                supporting_postings=supporting,
                confidence_reason=reason,
            )
        )
    return checked


def _fallback_empty_brief(
    role: str, location: str, run_notes: RunNotes
) -> MarketBrief:
    """Return an honest, non-crashing brief when 0 postings were collected."""
    return MarketBrief(
        role=role,
        location=location,
        summary=(
            f"No matching active postings were retrieved for {role} in {location} "
            f"after {run_notes.fetch_attempts} search cycle(s). "
            "Check API connectivity/credentials or broaden the role title and geography before launching a campaign."
        ),
        insights=[
            MarketInsight(
                finding="0 relevant postings were returned across the executed search plan.",
                confidence="Low",
                supporting_postings=0,
                confidence_reason="0 postings analysed (< 10 threshold; no market sample available).",
            )
        ],
        recommendations=MarketRecommendations(
            suggested_job_title=role,
            salary_band="Insufficient data (0 postings disclosed pay)",
            top_skills_for_jd=["Confirm core skills with hiring manager (0 postings analysed)"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Hard to fill",
            reason="Zero active listings retrieved; either supply/title match is very niche or the jobs API returned no results.",
        ),
        run_notes=run_notes,
    )


def write_brief_node(state: ScoutState) -> dict:
    """Generate the Pydantic MarketBrief from deterministic MarketMetrics and RunNotes."""
    role = state.get("role", "Unknown Role")
    location = state.get("location", "Unknown Location")
    metrics = state.get("computed_metrics") or MarketMetrics(
        total_fetched=0,
        relevant_count=0,
        recent_7d_count=0,
        recent_30d_count=0,
        disclosed_pay_count=0,
        disclosed_pay_pct=0.0,
        currency=state.get("currency") or "USD",
    )

    assumptions = list(state.get("assumptions") or [])
    fetch_attempts = state.get("fetch_attempts") or 0
    if metrics.relevant_count < MIN_RELEVANT_POSTINGS and fetch_attempts > 1:
        assumptions.append(
            f"Collected {metrics.relevant_count} relevant postings (< {MIN_RELEVANT_POSTINGS} target) after exhausting {fetch_attempts - 1} broaden-and-retry cycle(s); proceeding with available sample."
        )

    run_notes = RunNotes(
        qa_history=state.get("qa_history") or [],
        postings_fetched=metrics.total_fetched,
        postings_analysed=metrics.relevant_count,
        fetch_attempts=fetch_attempts,
        assumptions=assumptions,
        api_notes=state.get("search_status_note") or "",
    )

    if metrics.relevant_count == 0:
        return {"brief": _fallback_empty_brief(role, location, run_notes), "assumptions": assumptions}

    llm = get_structured_llm(MarketBriefDraft)
    prompt = (
        f"Role: {role}\n"
        f"Location: {location}\n"
        f"Seniority: {state.get('seniority') or 'Not specified'}\n"
        f"Work mode: {state.get('work_mode') or 'Not specified'}\n\n"
        f"Computed MarketMetrics (authoritative numbers):\n"
        f"{metrics.model_dump_json(indent=2)}\n\n"
        f"Assumptions & search notes:\n{assumptions}\n"
        f"API notes: {run_notes.api_notes}"
    )

    draft: MarketBriefDraft = llm.invoke(
        [
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    enforced_insights = _enforce_insight_confidence(draft.insights, metrics)
    brief = MarketBrief(
        role=role,
        location=location,
        summary=draft.summary,
        insights=enforced_insights,
        recommendations=draft.recommendations,
        hiring_outlook=draft.hiring_outlook,
        run_notes=run_notes,
    )
    return {"brief": brief, "assumptions": assumptions}


def render_brief_markdown(
    brief: MarketBrief, metrics: Optional[MarketMetrics] = None
) -> str:
    """Render a MarketBrief (and optional metrics summary table) as clean Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook.rating}**",
        f"> {brief.hiring_outlook.reason}",
        "",
        "## Key Insights",
    ]

    for ins in brief.insights:
        lines.append(
            f"- **[{ins.confidence} Confidence | {ins.supporting_postings} postings]** "
            f"{ins.finding} *({ins.confidence_reason})*"
        )

    lines.extend(
        [
            "",
            "## Recommendations for Job Description & Campaign",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills_for_jd)}",
        ]
    )

    if metrics is not None:
        lines.extend(
            [
                "",
                "## Supporting Metrics (Computed in Python)",
                f"- **Postings Fetched / Relevant:** {metrics.total_fetched} fetched / {metrics.relevant_count} relevant ({metrics.filtered_out_count} filtered out)",
                f"- **Recency:** {metrics.recent_7d_count} posted in last 7 days | {metrics.recent_30d_count} in last 30 days",
                f"- **Pay Transparency:** {metrics.disclosed_pay_count}/{metrics.relevant_count} postings ({metrics.disclosed_pay_pct}%)",
            ]
        )
        if metrics.salary_median is not None:
            lines.append(
                f"- **Annualized Compensation ({metrics.currency}):** "
                f"P25 {metrics.salary_p25:,.0f} | Median {metrics.salary_median:,.0f} | P75 {metrics.salary_p75:,.0f} "
                f"(Range: {metrics.salary_min:,.0f} – {metrics.salary_max:,.0f})"
            )
        if metrics.top_employers:
            emp_str = ", ".join(f"{e['company']} ({e['postings']})" for e in metrics.top_employers)
            lines.append(f"- **Top Hiring Employers:** {emp_str}")
        if metrics.top_skills:
            skill_str = ", ".join(
                f"{s['skill']} ({s['postings']}/{metrics.relevant_count}, {s['pct_of_relevant']}%)"
                for s in metrics.top_skills[:8]
            )
            lines.append(f"- **Top Extracted Skills:** {skill_str}")

    lines.extend(
        [
            "",
            "## Run Notes",
            f"- **Postings Fetched:** {brief.run_notes.postings_fetched}",
            f"- **Relevant Postings Analysed:** {brief.run_notes.postings_analysed}",
            f"- **Fetch Cycles:** {brief.run_notes.fetch_attempts}",
        ]
    )

    if brief.run_notes.qa_history:
        lines.append("- **Clarifying Questions & Answers:**")
        for qa in brief.run_notes.qa_history:
            lines.append(f"  - Q: {qa.get('questions', '')}")
            lines.append(f"    A: {qa.get('answer', '')}")
    else:
        lines.append("- **Clarifying Questions:** None (request was clear; pause skipped).")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions & Adjustments:**")
        for item in brief.run_notes.assumptions:
            lines.append(f"  - {item}")

    if brief.run_notes.api_notes:
        lines.append(f"- **API Notes:** {brief.run_notes.api_notes}")

    return "\n".join(lines) + "\n"
