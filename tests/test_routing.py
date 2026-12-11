"""Unit tests for LangGraph routing, HITL interrupt/resume, and deduplication."""

from __future__ import annotations

from unittest.mock import patch

from langgraph.types import Command

from scout.graph import build_graph, route_after_fetch, route_after_intake
from scout.nodes.fetcher import dedupe_postings
from scout.state import ClarificationAssessment, JobPosting, SearchPlan


def test_route_after_intake():
    assert route_after_intake({"is_request_clear": True}) == "plan_search"
    assert route_after_intake({"is_request_clear": False}) == "clarify"


def test_route_after_fetch_retry_cap():
    few = [JobPosting(id="1", title="Data Analyst")]
    many = [JobPosting(id=str(i), title=f"Data Analyst {i}") for i in range(20)]

    assert route_after_fetch({"raw_postings": few, "fetch_attempts": 1}) == "broaden_search"
    assert route_after_fetch({"raw_postings": few, "fetch_attempts": 2}) == "broaden_search"
    # After 2 retries (fetch_attempts == 3), must stop retrying and proceed to analyse
    assert route_after_fetch({"raw_postings": few, "fetch_attempts": 3}) == "analyse"
    assert route_after_fetch({"raw_postings": many, "fetch_attempts": 1}) == "analyse"


def test_dedupe_postings():
    p1 = JobPosting(id="101", title="Data Analyst", company="Acme", location="Bangalore")
    p2 = JobPosting(id="101", title="Data Analyst", company="Acme", location="Bangalore")
    p3 = JobPosting(id="102", title=" data   analyst ", company="ACME", location="bangalore")
    p4 = JobPosting(id="103", title="Senior Data Analyst", company="Beta", location="Bangalore")

    deduped = dedupe_postings([p1, p2, p3, p4])
    assert len(deduped) == 2
    assert [p.id for p in deduped] == ["101", "103"]


class _FakeStructuredLLM:
    def __init__(self, result):
        self._result = result

    def invoke(self, _messages):
        return self._result


class _FakeToolBoundLLM:
    def __init__(self):
        self.calls = 0

    def bind_tools(self, _tools):
        return self

    def invoke(self, _messages):
        self.calls += 1
        # Simulate one tool call on first turn, then finish
        class _Msg:
            def __init__(self, tool_calls):
                self.tool_calls = tool_calls

        if self.calls % 2 == 1:
            return _Msg(
                [
                    {
                        "id": "call_1",
                        "name": "search_adzuna_jobs",
                        "args": {"what": "Software Engineer", "where": "Austin, TX", "country": "us"},
                    }
                ]
            )
        return _Msg([])


def test_hitl_interrupt_and_resume_end_to_end():
    from scout.nodes.clarify import ClarificationResolution

    def fake_structured(schema, temperature=0.0):
        if schema is ClarificationAssessment:
            return _FakeStructuredLLM(
                ClarificationAssessment(
                    is_clear=False,
                    reason="Both 'Engineer' and 'Texas' are too broad.",
                    questions=["Which engineering discipline?", "Which city in Texas?"],
                )
            )
        if schema is ClarificationResolution:
            return _FakeStructuredLLM(
                ClarificationResolution(
                    updated_role="Software Engineer",
                    updated_location="Austin, TX",
                    is_still_too_vague=False,
                )
            )
        if schema is SearchPlan:
            return _FakeStructuredLLM(
                SearchPlan(
                    title_variants=["Software Engineer"],
                    location_query="Austin, TX",
                    country_code="us",
                    max_days_old=30,
                    target_postings=50,
                    rationale="Targeted Austin search",
                )
            )
        raise AssertionError(f"Unexpected schema {schema}")

    sample_postings = [
        JobPosting(id=str(i), title="Software Engineer", company=f"Co {i}", location="Austin, TX")
        for i in range(18)
    ]

    with (
        patch("scout.nodes.intake.get_structured_llm", side_effect=fake_structured),
        patch("scout.nodes.clarify.get_structured_llm", side_effect=fake_structured),
        patch("scout.nodes.planner.get_structured_llm", side_effect=fake_structured),
        patch("scout.nodes.fetcher.get_llm_with_fallback", return_value=_FakeToolBoundLLM()),
        patch(
            "scout.tools.adzuna.fetch_adzuna_page",
            return_value=(sample_postings, 18, None),
        ),
    ):
        graph = build_graph()
        config = {"configurable": {"thread_id": "test-thread-1"}}

        paused = graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
        assert "__interrupt__" in paused
        assert len(paused["__interrupt__"][0].value["questions"]) == 2

        resumed = graph.invoke(
            Command(resume="Software Engineer in Austin, TX"), config=config
        )
        assert "__interrupt__" not in resumed
        assert resumed["role"] == "Software Engineer"
        assert resumed["location"] == "Austin, TX"
        assert resumed["fetch_attempts"] == 1
        assert len(resumed["raw_postings"]) == 18
        assert resumed["brief"].run_notes.postings_fetched == 18
        assert len(resumed["brief"].run_notes.qa_history) == 1
