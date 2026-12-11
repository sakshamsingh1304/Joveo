"""Typed LangGraph state and Pydantic schemas for the Talent Market Scout Agent."""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


class ClarificationAssessment(BaseModel):
    """Structured LLM decision on whether a hiring request needs clarification."""

    is_clear: bool = Field(
        description="True when role and location are specific enough to search without guessing."
    )
    reason: str = Field(
        description="Short explanation of why the request is clear or what is ambiguous."
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty otherwise.",
    )


class SearchPlan(BaseModel):
    """Explicit search strategy produced before calling the jobs API."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=5,
        description="Job title search queries ordered from most specific to broader.",
    )
    location_query: str = Field(
        description="Location string passed to Adzuna 'where' parameter (city, state, or region)."
    )
    country_code: str = Field(
        description="Two-letter lowercase Adzuna country code (e.g. 'us', 'in', 'gb', 'ca', 'au')."
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=180,
        description="Maximum posting age in days.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=250,
        description="Target number of deduplicated postings to collect.",
    )
    rationale: str = Field(
        default="",
        description="Short explanation of why these search parameters were chosen.",
    )


class JobPosting(BaseModel):
    """Normalized representation of a single job posting from Adzuna."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    created: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    currency: str = "USD"
    description: str = ""
    redirect_url: Optional[str] = None


class PostingExtraction(BaseModel):
    """Per-posting structured extraction performed by the LLM in batches."""

    posting_id: str
    is_relevant: bool = Field(
        description="True if the posting genuinely matches the target role and seniority."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct canonical technical/domain skills mentioned in this posting.",
    )


class BatchAnalysis(BaseModel):
    """LLM extraction output for one batch of postings (<= 200 per batch)."""

    batch_index: int
    extractions: list[PostingExtraction] = Field(default_factory=list)


class MarketMetrics(BaseModel):
    """Deterministic Python-computed metrics traceable to fetched postings."""

    total_fetched: int
    relevant_count: int
    filtered_out_count: int = 0
    recent_7d_count: int
    recent_30d_count: int
    top_employers: list[dict[str, Any]] = Field(default_factory=list)
    disclosed_pay_count: int
    predicted_pay_count: int = 0
    disclosed_pay_pct: float
    currency: str
    salary_period: str = "annual"
    salary_min: Optional[float] = None
    salary_p25: Optional[float] = None
    salary_median: Optional[float] = None
    salary_p75: Optional[float] = None
    salary_max: Optional[float] = None
    top_skills: list[dict[str, Any]] = Field(default_factory=list)


class MarketInsight(BaseModel):
    """A single evidence-backed finding with a confidence rating."""

    finding: str = Field(description="Specific market insight grounded in computed metrics.")
    confidence: Literal["High", "Medium", "Low"]
    supporting_postings: int = Field(
        ge=0,
        description="Exact number of relevant postings supporting this finding.",
    )
    confidence_reason: str = Field(
        description="Why this confidence tag was assigned based on sample thresholds."
    )


class MarketRecommendations(BaseModel):
    """Actionable guidance a CSM can hand directly to a hiring client."""

    suggested_job_title: str
    salary_band: str
    top_skills_for_jd: list[str] = Field(min_length=1, max_length=10)


class HiringOutlook(BaseModel):
    """Single overall market difficulty classification with a one-line reason."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One-line evidence-backed reason for the rating.")


class RunNotes(BaseModel):
    """Audit trail for transparency in the final brief."""

    qa_history: list[dict[str, str]] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    fetch_attempts: int = 0
    assumptions: list[str] = Field(default_factory=list)
    api_notes: str = ""


class MarketBrief(BaseModel):
    """Final structured market brief rendered to JSON and Markdown."""

    role: str
    location: str
    summary: str = Field(description="2-3 sentences summarizing the talent market.")
    insights: list[MarketInsight] = Field(min_length=1)
    recommendations: MarketRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class ScoutState(TypedDict, total=False):
    """Explicit typed state shared across all nodes in the LangGraph StateGraph."""

    # --- Intake inputs ---
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]

    # --- Clarification (HITL) ---
    is_request_clear: bool
    clarity_reason: str
    clarifying_questions: list[str]
    qa_history: list[dict[str, str]]
    clarify_attempts: int

    # --- Search planning & fetching ---
    search_plan: Optional[SearchPlan]
    fetch_attempts: int
    raw_postings: list[JobPosting]
    search_status_note: str

    # --- Analysis & brief ---
    batch_extractions: list[BatchAnalysis]
    computed_metrics: Optional[MarketMetrics]
    assumptions: list[str]
    brief: Optional[MarketBrief]
