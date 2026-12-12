"""Unit tests for LangGraph routing, HITL interrupt/resume, API error handling, and dedupe."""

from __future__ import annotations

from unittest.mock import patch

import httpx
from langgraph.types import Command

from scout.graph import build_graph, route_after_fetch, route_after_intake
from scout.nodes.fetcher import dedupe_postings
from scout.state import ClarificationAssessment, JobPosting, SearchPlan
from scout.tools.adzuna import fetch_adzuna_page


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


def test_adzuna_handles_missing_keys_and_rate_limit(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    postings, count, err = fetch_adzuna_page("Data Analyst", "Bangalore", country="in")
    assert postings == []
    assert count == 0
    assert "Missing ADZUNA_APP_ID" in (err or "")

    monkeypatch.setenv("ADZUNA_APP_ID", "demo-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "demo-key")

    class _RateLimitResp:
        status_code = 429
        text = "Too Many Requests"

    with (
        patch("scout.tools.adzuna.httpx.Client") as mock_client,
        patch("scout.tools.adzuna.time.sleep") as mock_sleep,
    ):
        mock_client.return_value.__enter__.return_value.get.return_value = _RateLimitResp()
        postings, count, err = fetch_adzuna_page("Data Analyst", "Austin", country="us", max_retries=3)
        assert postings == []
        assert "429" in (err or "")
        assert mock_sleep.call_count == 2

    with (
        patch("scout.tools.adzuna.httpx.Client") as mock_client,
        patch("scout.tools.adzuna.time.sleep"),
    ):
        mock_client.return_value.__enter__.return_value.get.side_effect = httpx.TimeoutException("timed out")
        postings, count, err = fetch_adzuna_page("Data Analyst", "Austin", country="us", max_retries=2)
        assert postings == []
        assert "timeout" in (err or "").lower()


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


def test_hitl_interrupt_vague_reask_and_resume_end_to_end():
    from scout.nodes.clarify import ClarificationResolution
    from scout.nodes.writer import MarketBriefDraft
    from scout.state import BatchAnalysis, HiringOutlook, MarketInsight, MarketRecommendations, PostingExtraction

    clarify_calls = {"count": 0}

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
            clarify_calls["count"] += 1
            if clarify_calls["count"] == 1:
                return _FakeStructuredLLM(
                    ClarificationResolution(
                        updated_role="Engineer",
                        updated_location="Texas",
                        is_still_too_vague=True,
                        follow_up_question="Please pick a discipline (e.g. Software) and city (e.g. Austin).",
                    )
                )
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
        if schema is BatchAnalysis:
            return _FakeStructuredLLM(
                BatchAnalysis(
                    batch_index=0,
                    extractions=[
                        PostingExtraction(posting_id=str(i), is_relevant=True, skills=["Python", "AWS"])
                        for i in range(18)
                    ],
                )
            )
        if schema is MarketBriefDraft:
            return _FakeStructuredLLM(
                MarketBriefDraft(
                    summary="Active market for Software Engineers in Austin, TX across 18 sampled postings.",
                    insights=[
                        MarketInsight(
                            finding="18 relevant postings found in Austin, TX.",
                            confidence="Medium",
                            supporting_postings=18,
                            confidence_reason="threshold",
                        ),
                        MarketInsight(
                            finding="Python and AWS lead technical demand.",
                            confidence="Medium",
                            supporting_postings=18,
                            confidence_reason="threshold",
                        ),
                        MarketInsight(
                            finding="0 postings disclosed salary in this mock sample.",
                            confidence="Low",
                            supporting_postings=0,
                            confidence_reason="threshold",
                        ),
                    ],
                    recommendations=MarketRecommendations(
                        suggested_job_title="Software Engineer",
                        salary_band="Confirm range with client (no disclosed pay in sample)",
                        top_skills_for_jd=["Python", "AWS"],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        reason="Steady employer demand for Python and cloud skills in Austin.",
                    ),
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
        patch("scout.nodes.analyser.get_structured_llm", side_effect=fake_structured),
        patch("scout.nodes.writer.get_structured_llm", side_effect=fake_structured),
        patch("scout.tools.adzuna.fetch_adzuna_page", return_value=(sample_postings, 18, None)),
    ):
        graph = build_graph()
        config = {"configurable": {"thread_id": "test-thread-vague"}}

        paused_1 = graph.invoke({"role": "Engineer", "location": "Texas"}, config=config)
        assert "__interrupt__" in paused_1

        # First reply is vague -> triggers one re-ask pause
        paused_2 = graph.invoke(Command(resume="not sure"), config=config)
        assert "__interrupt__" in paused_2
        assert paused_2["__interrupt__"][0].value["attempt"] == 2

        # Second reply resolves it -> proceeds to complete brief
        resumed = graph.invoke(Command(resume="Software Engineer in Austin, TX"), config=config)
        assert "__interrupt__" not in resumed
        assert resumed["role"] == "Software Engineer"
        assert resumed["location"] == "Austin, TX"
        assert resumed["brief"].run_notes.postings_analysed == 18
        assert len(resumed["brief"].run_notes.qa_history) == 2


def test_broaden_and_retry_loop_executes_max_two_retries():
    from scout.nodes.writer import MarketBriefDraft
    from scout.state import BatchAnalysis, HiringOutlook, MarketInsight, MarketRecommendations, PostingExtraction

    few_postings = [
        JobPosting(id=str(i), title="Embedded Rust Engineer", company=f"Co {i}", location="Boise, ID")
        for i in range(4)
    ]

    def fake_structured(schema, temperature=0.0):
        if schema is ClarificationAssessment:
            return _FakeStructuredLLM(
                ClarificationAssessment(is_clear=True, reason="Specific role and city.", questions=[])
            )
        if schema is SearchPlan:
            return _FakeStructuredLLM(
                SearchPlan(
                    title_variants=["Embedded Rust Engineer"],
                    location_query="Boise, ID",
                    country_code="us",
                    max_days_old=30,
                    target_postings=50,
                )
            )
        if schema is BatchAnalysis:
            return _FakeStructuredLLM(
                BatchAnalysis(
                    batch_index=0,
                    extractions=[
                        PostingExtraction(posting_id=str(i), is_relevant=True, skills=["Rust", "C"])
                        for i in range(4)
                    ],
                )
            )
        if schema is MarketBriefDraft:
            return _FakeStructuredLLM(
                MarketBriefDraft(
                    summary="Thin niche market with 4 postings after broadening.",
                    insights=[
                        MarketInsight(
                            finding="Only 4 relevant postings found.",
                            confidence="High",  # enforced down to Low by writer guardrail
                            supporting_postings=4,
                            confidence_reason="placeholder",
                        ),
                        MarketInsight(
                            finding="0 postings disclosed salary.",
                            confidence="High",
                            supporting_postings=0,
                            confidence_reason="placeholder",
                        ),
                        MarketInsight(
                            finding="Rust and C lead extracted skills.",
                            confidence="High",
                            supporting_postings=4,
                            confidence_reason="placeholder",
                        ),
                    ],
                    recommendations=MarketRecommendations(
                        suggested_job_title="Embedded Rust Engineer",
                        salary_band="Insufficient salary data",
                        top_skills_for_jd=["Rust", "C"],
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Hard to fill",
                        reason="Very small sample of 4 postings even after broadening search.",
                    ),
                )
            )
        raise AssertionError(f"Unexpected schema {schema}")

    with (
        patch("scout.nodes.intake.get_structured_llm", side_effect=fake_structured),
        patch("scout.nodes.planner.get_structured_llm", side_effect=fake_structured),
        patch("scout.nodes.fetcher.get_llm_with_fallback", return_value=_FakeToolBoundLLM()),
        patch("scout.nodes.analyser.get_structured_llm", side_effect=fake_structured),
        patch("scout.nodes.writer.get_structured_llm", side_effect=fake_structured),
        patch("scout.tools.adzuna.fetch_adzuna_page", return_value=(few_postings, 4, None)),
    ):
        graph = build_graph()
        config = {"configurable": {"thread_id": "test-thread-broaden"}}
        final = graph.invoke({"role": "Embedded Rust Engineer", "location": "Boise, ID"}, config=config)

        assert final["fetch_attempts"] == 3  # 1 initial + 2 retries
        assert final["brief"].run_notes.fetch_attempts == 3
        assert all(ins.confidence == "Low" for ins in final["brief"].insights)
        assert any("Retry 1" in a for a in final["brief"].run_notes.assumptions)
        assert any("Retry 2" in a for a in final["brief"].run_notes.assumptions)
        assert any("exhausting 2 broaden-and-retry" in a for a in final["brief"].run_notes.assumptions)


def test_structured_llm_uses_fallback_when_primary_fails():
    from langchain_core.runnables import RunnableLambda

    primary = RunnableLambda(lambda _x: (_ for _ in ()).throw(RuntimeError("Primary 429")))
    fallback = RunnableLambda(lambda _x: ClarificationAssessment(is_clear=True, reason="ok", questions=[]))

    chain = primary.with_fallbacks([fallback])
    res = chain.invoke("Role: Data Analyst, Location: Bangalore")
    assert res.is_clear is True

