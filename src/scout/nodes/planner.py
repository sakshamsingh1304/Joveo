"""Search planning and retry-broadening nodes."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import get_structured_llm
from scout.state import ScoutState, SearchPlan
from scout.tools.adzuna import SUPPORTED_COUNTRIES

PLAN_SYSTEM_PROMPT = f"""You design an Adzuna Jobs API search plan for a talent market scout.
Produce:
1. title_variants: 2 to 4 realistic job title search queries (start with exact role + seniority if provided, then common market equivalents).
2. location_query: clean city/region/state string for Adzuna's `where` parameter. If work_mode is 'remote', use 'remote' or the country/region name cleanly.
3. country_code: MUST be one of the supported two-letter Adzuna country codes: {sorted(SUPPORTED_COUNTRIES)}.
   Examples: Bangalore/Mumbai/Delhi -> 'in'; Austin/Texas/New York -> 'us'; London/Manchester -> 'gb'; Toronto -> 'ca'; Sydney -> 'au'; Singapore -> 'sg'.
4. max_days_old: start with 30 days.
5. target_postings: usually 60 to 100 postings (enough for High-confidence stats without wasting API quota).
6. rationale: 1 sentence explaining the plan."""


def plan_search_node(state: ScoutState) -> dict:
    """Create the initial structured SearchPlan from clarified state."""
    prompt = (
        f"Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Seniority: {state.get('seniority') or 'Any'}\n"
        f"Work mode: {state.get('work_mode') or 'Any'}\n"
        f"Clarification history: {state.get('qa_history') or []}"
    )

    llm = get_structured_llm(SearchPlan)
    plan: SearchPlan = llm.invoke(
        [
            SystemMessage(content=PLAN_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    # Guard country code in case the model emits uppercase or an invalid code
    country = plan.country_code.strip().lower()
    if country not in SUPPORTED_COUNTRIES:
        country = "us"
    plan = plan.model_copy(update={"country_code": country})

    return {"search_plan": plan}


def broaden_search_node(state: ScoutState) -> dict:
    """Broaden search parameters deterministically when too few postings were found."""
    plan = state.get("search_plan")
    attempt = state.get("fetch_attempts") or 1
    assumptions = list(state.get("assumptions") or [])

    if plan is None:
        return {}

    role = state.get("role") or plan.title_variants[0]
    new_days = min(plan.max_days_old + 30, 90)
    new_variants = list(plan.title_variants)

    # On retry 1: widen date range and drop seniority prefix from variants if present.
    # On retry 2: broaden location to empty/country-wide if city was narrow, and expand window to 90 days.
    new_location = plan.location_query
    if attempt == 1:
        if role not in new_variants:
            new_variants.append(role)
        # Strip common seniority modifiers to widen recall
        for prefix in ("senior ", "sr ", "junior ", "jr ", "lead ", "staff ", "principal "):
            if role.lower().startswith(prefix):
                base_role = role[len(prefix) :].strip()
                if base_role and base_role not in new_variants:
                    new_variants.append(base_role)
        note = (
            f"Retry 1: broadened search window to {new_days} days and expanded title variants "
            f"({new_variants[:5]}) because initial fetch found fewer than threshold postings."
        )
    else:
        new_days = 90
        if "," in new_location:
            # e.g., "Austin, TX" -> "TX" or broader region
            new_location = new_location.split(",")[-1].strip()
        elif new_location:
            # Drop narrow city filter to search country-wide on final retry
            new_location = ""
        note = (
            f"Retry 2: broadened location to '{new_location or 'country-wide'}' and window to {new_days} days."
        )

    assumptions.append(note)
    broadened = plan.model_copy(
        update={
            "title_variants": new_variants[:5],
            "location_query": new_location,
            "max_days_old": new_days,
            "rationale": note,
        }
    )

    return {
        "search_plan": broadened,
        "assumptions": assumptions,
        "search_status_note": note,
    }
