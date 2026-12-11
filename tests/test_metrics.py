"""Unit tests for batched analysis, salary normalization, skill merging, and brief rendering."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from scout.nodes.analyser import (
    analyse_node,
    canonicalize_skill,
    compute_market_metrics,
    normalize_salary_to_annual,
    percentile,
    split_into_batches,
)
from scout.nodes.writer import (
    MarketBriefDraft,
    confidence_for_count,
    render_brief_markdown,
    write_brief_node,
)
from scout.state import (
    BatchAnalysis,
    HiringOutlook,
    JobPosting,
    MarketInsight,
    MarketRecommendations,
    PostingExtraction,
)


def test_split_into_batches_over_200():
    under_200 = [JobPosting(id=str(i), title="Data Analyst") for i in range(120)]
    over_200 = [JobPosting(id=str(i), title="Data Analyst") for i in range(250)]

    assert len(split_into_batches(under_200)) == 1
    batches = split_into_batches(over_200)
    assert len(batches) == 2
    assert len(batches[0]) == 150
    assert len(batches[1]) == 100


def test_canonicalize_and_count_skill_once_per_posting():
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("postgresql") == "PostgreSQL"
    assert canonicalize_skill("PowerBI") == "Power BI"
    assert canonicalize_skill("k8s") == "Kubernetes"

    postings = [
        JobPosting(id="1", title="Data Analyst", company="Acme"),
        JobPosting(id="2", title="Data Analyst", company="Beta"),
    ]
    extractions = {
        "1": PostingExtraction(
            posting_id="1",
            is_relevant=True,
            # Duplicate variants within the same posting must count once
            skills=["Postgres", "PostgreSQL", "SQL", "sql"],
        ),
        "2": PostingExtraction(
            posting_id="2",
            is_relevant=True,
            skills=["postgresql", "Python"],
        ),
    }

    metrics, _ = compute_market_metrics(postings, extractions, target_currency="USD")
    skill_map = {s["skill"]: s["postings"] for s in metrics.top_skills}
    assert skill_map["PostgreSQL"] == 2
    assert skill_map["SQL"] == 1
    assert skill_map["Python"] == 1


def test_salary_normalization_hourly_monthly_annual_and_percentiles():
    hourly_ann, notes_h = normalize_salary_to_annual(50, "USD", "USD")
    assert hourly_ann == 104000.0
    assert any("hourly" in n.lower() for n in notes_h)

    monthly_inr_ann, notes_m = normalize_salary_to_annual(80000, "INR", "INR")
    assert monthly_inr_ann == 960000.0
    assert any("monthly" in n.lower() for n in notes_m)

    assert percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert percentile([10, 20, 30, 40, 50], 25) == 20.0
    assert percentile([10, 20, 30, 40, 50], 75) == 40.0


def test_compute_metrics_missing_salaries_and_recency():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [
        JobPosting(
            id="1",
            title="Data Analyst",
            company="Acme",
            created=(now - timedelta(days=2)).isoformat(),
            salary_min=80000,
            salary_max=100000,
            currency="USD",
        ),
        JobPosting(
            id="2",
            title="Data Analyst",
            company="Acme",
            created=(now - timedelta(days=12)).isoformat(),
            salary_min=50,  # hourly -> 104,000
            salary_max=60,  # hourly -> 124,800 -> midpoint 114,400
            currency="USD",
            salary_is_predicted=True,
        ),
        JobPosting(
            id="3",
            title="Data Analyst",
            company="Beta",
            created=(now - timedelta(days=45)).isoformat(),
            salary_min=None,
            salary_max=None,
            currency="USD",
        ),
        JobPosting(
            id="4",
            title="Mechanical Engineer",  # filtered out
            company="Gamma",
            currency="USD",
        ),
    ]
    extractions = {
        "1": PostingExtraction(posting_id="1", is_relevant=True, skills=["SQL"]),
        "2": PostingExtraction(posting_id="2", is_relevant=True, skills=["SQL", "Tableau"]),
        "3": PostingExtraction(posting_id="3", is_relevant=True, skills=["Python"]),
        "4": PostingExtraction(posting_id="4", is_relevant=False, skills=["CAD"]),
    }

    metrics, _ = compute_market_metrics(postings, extractions, target_currency="USD", now=now)
    assert metrics.total_fetched == 4
    assert metrics.relevant_count == 3
    assert metrics.filtered_out_count == 1
    assert metrics.recent_7d_count == 1
    assert metrics.recent_30d_count == 2
    assert metrics.disclosed_pay_count == 2
    assert metrics.predicted_pay_count == 1
    assert metrics.disclosed_pay_pct == 66.7
    assert metrics.salary_min == 90000.0
    assert metrics.salary_max == 114400.0
    assert metrics.top_employers[0] == {"company": "Acme", "postings": 2}


def test_confidence_thresholds_and_empty_brief():
    assert confidence_for_count(35, "volume")[0] == "High"
    assert confidence_for_count(15, "volume")[0] == "Medium"
    assert confidence_for_count(4, "volume")[0] == "Low"
    assert confidence_for_count(15, "salary")[0] == "High"
    assert confidence_for_count(8, "salary")[0] == "Medium"
    assert confidence_for_count(2, "salary")[0] == "Low"

    empty_res = analyse_node({"role": "Niche Role", "location": "Small Town", "raw_postings": []})
    brief_res = write_brief_node(
        {
            "role": "Niche Role",
            "location": "Small Town",
            "computed_metrics": empty_res["computed_metrics"],
            "assumptions": empty_res["assumptions"],
            "fetch_attempts": 3,
            "search_status_note": "Adzuna returned 0 results.",
        }
    )
    brief = brief_res["brief"]
    assert brief.hiring_outlook.rating == "Hard to fill"
    assert brief.insights[0].confidence == "Low"
    md = render_brief_markdown(brief, empty_res["computed_metrics"])
    assert "Niche Role" in md
    assert "Hard to fill" in md


def test_batched_analysis_and_writer_end_to_end():
    postings = [
        JobPosting(
            id=str(i),
            title="Data Analyst",
            company=f"Company {i % 5}",
            location="Bangalore",
            salary_min=800000 + (i * 1000),
            salary_max=1200000 + (i * 1000),
            currency="INR",
            description="Looking for SQL, Python, and Postgres.",
        )
        for i in range(210)
    ]

    class _FakeBatchLLM:
        def invoke(self, messages):
            content = messages[-1].content
            batch_idx = 0 if "Batch 0" in content else 1
            start = 0 if batch_idx == 0 else 150
            end = 150 if batch_idx == 0 else 210
            return BatchAnalysis(
                batch_index=batch_idx,
                extractions=[
                    PostingExtraction(
                        posting_id=str(i),
                        is_relevant=True,
                        skills=["SQL", "Postgres", "Python"],
                    )
                    for i in range(start, end)
                ],
            )

    class _FakeWriterLLM:
        def invoke(self, _messages):
            return MarketBriefDraft(
                summary="Strong hiring demand for Data Analysts in Bangalore across 210 postings.",
                insights=[
                    MarketInsight(
                        finding="210 relevant postings analysed with steady hiring across top employers.",
                        confidence="Low",  # deliberately wrong to verify Python threshold enforcement
                        supporting_postings=210,
                        confidence_reason="placeholder",
                    ),
                    MarketInsight(
                        finding="Median annualized pay is INR 1,104,500 across 210 disclosed postings.",
                        confidence="Low",
                        supporting_postings=210,
                        confidence_reason="placeholder",
                    ),
                    MarketInsight(
                        finding="SQL, PostgreSQL, and Python appear in 100% of analysed postings.",
                        confidence="High",
                        supporting_postings=210,
                        confidence_reason="placeholder",
                    ),
                ],
                recommendations=MarketRecommendations(
                    suggested_job_title="Data Analyst",
                    salary_band="INR 1,050,000 - 1,160,000/yr",
                    top_skills_for_jd=["SQL", "PostgreSQL", "Python"],
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive",
                    reason="210 active openings indicate active demand across employers.",
                ),
            )

    with (
        patch("scout.nodes.analyser.get_structured_llm", return_value=_FakeBatchLLM()),
        patch("scout.nodes.writer.get_structured_llm", return_value=_FakeWriterLLM()),
    ):
        analysed = analyse_node({"role": "Data Analyst", "location": "Bangalore", "raw_postings": postings})
        assert len(analysed["batch_extractions"]) == 2
        assert analysed["computed_metrics"].relevant_count == 210
        assert analysed["computed_metrics"].top_skills[1]["skill"] in {"PostgreSQL", "SQL", "Python"}

        written = write_brief_node(
            {
                "role": "Data Analyst",
                "location": "Bangalore",
                "computed_metrics": analysed["computed_metrics"],
                "assumptions": analysed["assumptions"],
                "fetch_attempts": 1,
            }
        )
        brief = written["brief"]
        # Enforced by Python thresholds -> all 3 should be High
        assert all(i.confidence == "High" for i in brief.insights)
        md = render_brief_markdown(brief, analysed["computed_metrics"])
        assert "PostgreSQL" in md
        assert "210" in md
