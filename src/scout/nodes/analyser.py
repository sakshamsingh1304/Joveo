"""Analysis node (Day 1 placeholder; full batched analysis + Python metrics in Day 2)."""

from __future__ import annotations

from scout.state import MarketMetrics, ScoutState


def analyse_node(state: ScoutState) -> dict:
    """Day 1 stub that summarizes fetched posting count before Day 2 batched analysis."""
    postings = state.get("raw_postings") or []
    metrics = MarketMetrics(
        total_fetched=len(postings),
        relevant_count=len(postings),
        recent_7d_count=0,
        recent_30d_count=0,
        top_employers=[],
        disclosed_pay_count=0,
        disclosed_pay_pct=0.0,
        currency=state.get("currency") or (postings[0].currency if postings else "USD"),
        top_skills=[],
    )
    return {"computed_metrics": metrics}
