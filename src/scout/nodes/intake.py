"""Intake node: normalize request and evaluate whether clarification is needed."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import get_structured_llm
from scout.state import ClarificationAssessment, ScoutState

INTAKE_SYSTEM_PROMPT = """You are a senior recruiting market analyst triaging a new hiring request.
Decide whether the request is specific enough to query a jobs API immediately, or whether it is ambiguous and needs 1-3 short clarifying questions.

Mark is_clear = False ONLY when ambiguity would materially skew job search results, such as:
- A broad generic role title without a discipline (e.g., "Engineer", "Analyst", "Manager", "Developer", "Consultant").
- A very broad geography like an entire large state or country when a city/metro or remote preference matters (e.g., "Texas", "California", "USA", "India", "UK") UNLESS work_mode is explicitly "remote".
- Contradictory or nonsensical inputs.

Mark is_clear = True when the role has a clear discipline AND the location is a specific city/metro (or "remote"), e.g.:
- "Data Analyst" in "Bangalore" -> CLEAR
- "Senior Backend Engineer" in "Austin, TX" -> CLEAR
- "Product Manager" in "London" -> CLEAR

If is_clear is False, write 1 to 3 concise, targeted questions (e.g., asking for engineering discipline, target city vs statewide, or seniority/remote preference)."""


def intake_node(state: ScoutState) -> dict:
    """Validate and classify whether the incoming hiring request is clear."""
    role = (state.get("role") or "").strip()
    location = (state.get("location") or "").strip()
    seniority = state.get("seniority")
    work_mode = state.get("work_mode")
    currency = state.get("currency")

    if not role or not location:
        questions = []
        if not role:
            questions.append("What specific job role or title are you hiring for?")
        if not location:
            questions.append("Which city/region (or remote) are you hiring in?")
        return {
            "is_request_clear": False,
            "clarity_reason": "Missing required role or location.",
            "clarifying_questions": questions,
            "qa_history": state.get("qa_history") or [],
            "clarify_attempts": state.get("clarify_attempts") or 0,
            "fetch_attempts": 0,
            "raw_postings": [],
            "assumptions": state.get("assumptions") or [],
        }

    user_summary = (
        f"Role: {role}\n"
        f"Location: {location}\n"
        f"Seniority: {seniority or 'Not specified'}\n"
        f"Work mode: {work_mode or 'Not specified'}\n"
        f"Preferred currency: {currency or 'Not specified'}"
    )

    llm = get_structured_llm(ClarificationAssessment)
    assessment: ClarificationAssessment = llm.invoke(
        [
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(content=user_summary),
        ]
    )

    questions = assessment.questions[:3] if not assessment.is_clear else []
    if not assessment.is_clear and not questions:
        questions = [
            f"Could you clarify the specific specialization or seniority for '{role}'?",
            f"Should we focus on a specific city within '{location}' or search across the whole area?",
        ]

    return {
        "role": role,
        "location": location,
        "is_request_clear": assessment.is_clear,
        "clarity_reason": assessment.reason,
        "clarifying_questions": questions,
        "qa_history": state.get("qa_history") or [],
        "clarify_attempts": state.get("clarify_attempts") or 0,
        "fetch_attempts": 0,
        "raw_postings": [],
        "assumptions": state.get("assumptions") or [],
    }
