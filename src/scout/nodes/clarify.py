"""Human-in-the-loop clarify node using LangGraph interrupt()."""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from scout.config import MAX_CLARIFY_ATTEMPTS, get_structured_llm
from scout.state import ScoutState


class ClarificationResolution(BaseModel):
    """Structured interpretation of the user's answer to clarifying questions."""

    updated_role: str = Field(description="Refined specific role title.")
    updated_location: str = Field(description="Refined target location.")
    updated_seniority: Optional[str] = Field(default=None)
    updated_work_mode: Optional[str] = Field(default=None)
    updated_currency: Optional[str] = Field(default=None)
    is_still_too_vague: bool = Field(
        default=False,
        description="True ONLY if the user's reply gives zero actionable direction (e.g. 'idk' or blank).",
    )
    follow_up_question: Optional[str] = Field(
        default=None,
        description="Single concise follow-up question if is_still_too_vague is True.",
    )
    assumption_made: Optional[str] = Field(
        default=None,
        description="Explicit assumption recorded if the user left a detail open-ended.",
    )


RESOLVE_SYSTEM_PROMPT = """You interpret a user's response to clarifying questions about a hiring request.
Update the role, location, seniority, work_mode, and currency using the user's reply.

Rules:
- If the user provides concrete details (e.g. "Software Engineer in Austin, senior"), update the fields and set is_still_too_vague = False.
- If the user answers loosely (e.g. "any tech role, anywhere in Texas" or "you decide"), pick a sensible default (e.g. "Software Engineer", "Austin, TX"), set is_still_too_vague = False, and record the choice in assumption_made so it is transparent in run notes.
- Set is_still_too_vague = True ONLY when the reply is completely non-responsive or unintelligible (e.g. "", "?", "yes")."""


def clarify_node(state: ScoutState) -> dict:
    """Pause the graph via interrupt(), collect user input, and update typed state."""
    questions = state.get("clarifying_questions") or [
        "Could you specify the exact role specialization and target city?"
    ]
    attempt = (state.get("clarify_attempts") or 0) + 1

    # Pause execution here; MemorySaver checkpoints state on the active thread.
    # Resumes when the caller invokes graph.invoke(Command(resume=answer), config=...).
    user_response = interrupt(
        {
            "type": "clarification_needed",
            "attempt": attempt,
            "reason": state.get("clarity_reason", ""),
            "questions": questions,
        }
    )

    answer_text = str(user_response).strip() if user_response is not None else ""
    qa_history = list(state.get("qa_history") or [])
    qa_history.append(
        {
            "questions": " | ".join(questions),
            "answer": answer_text or "(empty response)",
        }
    )

    assumptions = list(state.get("assumptions") or [])

    if not answer_text and attempt >= MAX_CLARIFY_ATTEMPTS:
        assumptions.append(
            f"User did not provide clarification after {attempt} attempts; proceeding with original request '{state.get('role')}' in '{state.get('location')}'."
        )
        return {
            "qa_history": qa_history,
            "clarify_attempts": attempt,
            "is_request_clear": True,
            "assumptions": assumptions,
        }

    prompt = (
        f"Original request:\n"
        f"- Role: {state.get('role')}\n"
        f"- Location: {state.get('location')}\n"
        f"- Seniority: {state.get('seniority') or 'Not specified'}\n"
        f"- Work mode: {state.get('work_mode') or 'Not specified'}\n"
        f"- Currency: {state.get('currency') or 'Not specified'}\n\n"
        f"Questions asked: {questions}\n"
        f"User answer: {answer_text!r}"
    )

    llm = get_structured_llm(ClarificationResolution)
    resolved: ClarificationResolution = llm.invoke(
        [
            SystemMessage(content=RESOLVE_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    if resolved.assumption_made:
        assumptions.append(resolved.assumption_made)

    # Allow at most one re-ask on a completely vague answer, then force proceed with assumptions.
    if resolved.is_still_too_vague and attempt < MAX_CLARIFY_ATTEMPTS:
        follow_up = resolved.follow_up_question or (
            f"To search accurately, please name a specific specialization for '{state.get('role')}' and/or city in '{state.get('location')}'."
        )
        return {
            "qa_history": qa_history,
            "clarify_attempts": attempt,
            "is_request_clear": False,
            "clarifying_questions": [follow_up],
            "clarity_reason": "Initial clarifying answer was too vague to narrow the search.",
            "assumptions": assumptions,
        }

    if resolved.is_still_too_vague:
        assumptions.append(
            f"Clarifying answer remained vague after {attempt} attempts; proceeding with best-effort interpretation ({resolved.updated_role} in {resolved.updated_location})."
        )

    return {
        "role": resolved.updated_role or state.get("role", ""),
        "location": resolved.updated_location or state.get("location", ""),
        "seniority": resolved.updated_seniority or state.get("seniority"),
        "work_mode": resolved.updated_work_mode or state.get("work_mode"),
        "currency": resolved.updated_currency or state.get("currency"),
        "qa_history": qa_history,
        "clarify_attempts": attempt,
        "is_request_clear": True,
        "assumptions": assumptions,
    }
