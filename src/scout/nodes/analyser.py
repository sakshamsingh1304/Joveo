"""Batched LLM extraction and deterministic Python metric calculation."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import math
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import BATCH_SIZE, BATCH_TRIGGER_THRESHOLD, get_structured_llm
from scout.state import (
    BatchAnalysis,
    JobPosting,
    MarketMetrics,
    PostingExtraction,
    ScoutState,
)

EXTRACTION_SYSTEM_PROMPT = """You are extracting structured job-market data from a batch of job postings.
For EVERY posting_id in the batch:
1. Set is_relevant = True if the posting genuinely matches the target role, location/work_mode, and seniority (be reasonable, not overly strict—keep closely related titles, drop clearly unrelated roles).
2. Extract distinct technical, domain, and tool skills required or preferred in the posting.
   - Normalize obvious spelling variants (e.g., "Postgres" -> "PostgreSQL", "JS" -> "JavaScript", "K8s" -> "Kubernetes", "PowerBI" -> "Power BI", "MS Excel" -> "Microsoft Excel").
   - List each skill at most ONCE per posting.
   - Keep skill names concise (1-3 words), e.g., "Python", "SQL", "Tableau", "AWS", "Stakeholder Management"."""

# Approximate static FX rates to USD for deterministic cross-currency normalization.
# Any conversion performed is explicitly logged in RunNotes.assumptions.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
    "CHF": 1.13,
    "NZD": 0.59,
    "INR": 0.0118,
    "ZAR": 0.055,
    "BRL": 0.17,
    "MXN": 0.050,
    "PLN": 0.25,
}

# Canonical skill alias table applied deterministically after LLM extraction.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud (GCP)",
    "google cloud": "Google Cloud (GCP)",
    "google cloud platform": "Google Cloud (GCP)",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "excel": "Microsoft Excel",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node": "Node.js",
    "sklearn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "scikit-learn": "Scikit-learn",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "cicd": "CI/CD",
    "ci/cd": "CI/CD",
    "mysql": "MySQL",
    "sql": "SQL",
    "nosql": "NoSQL",
    "tableau": "Tableau",
    "snowflake": "Snowflake",
    "dbt": "dbt",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "docker": "Docker",
    "terraform": "Terraform",
    "git": "Git",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize common skill spelling variants into one canonical label."""
    cleaned = " ".join(raw_skill.strip().split())
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def split_into_batches(
    postings: list[JobPosting], batch_size: int = BATCH_SIZE
) -> list[list[JobPosting]]:
    """Split postings into bounded batches whenever volume exceeds threshold."""
    if not postings:
        return []
    if len(postings) <= BATCH_TRIGGER_THRESHOLD and len(postings) <= batch_size:
        return [postings]
    return [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]


def normalize_salary_to_annual(
    amount: float,
    source_currency: str,
    target_currency: str,
) -> tuple[float, list[str]]:
    """Normalize hourly/weekly/monthly/annual pay into annual target_currency."""
    notes: list[str] = []
    src = (source_currency or "USD").upper()
    tgt = (target_currency or src).upper()

    annual = float(amount)
    if src == "INR":
        if 0 < annual <= 5_000:
            annual *= 2080
            notes.append("Converted apparent INR hourly rates (<= 5,000) to annual (x 2,080 hrs).")
        elif 5_000 < annual <= 150_000:
            annual *= 12
            notes.append("Converted apparent INR monthly salaries (5,001-150,000) to annual (x 12).")
    else:
        if 0 < annual <= 250:
            annual *= 2080
            notes.append(f"Converted apparent {src} hourly rates (<= 250) to annual (x 2,080 hrs).")
        elif 250 < annual <= 2_500:
            annual *= 52
            notes.append(f"Converted apparent {src} weekly rates (251-2,500) to annual (x 52).")
        elif 2_500 < annual <= 15_000:
            annual *= 12
            notes.append(f"Converted apparent {src} monthly salaries (2,501-15,000) to annual (x 12).")

    if src != tgt:
        src_rate = FX_TO_USD.get(src)
        tgt_rate = FX_TO_USD.get(tgt)
        if src_rate and tgt_rate:
            annual = annual * (src_rate / tgt_rate)
            notes.append(f"Converted currency from {src} to {tgt} using static reference FX rates.")
        else:
            notes.append(f"Kept {src} salary figure because FX rate to {tgt} is unavailable.")

    return round(annual, 2), notes


def percentile(sorted_values: list[float], pct: float) -> Optional[float]:
    """Compute linear-interpolated percentile (0-100) in pure Python."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[int(rank)], 2)
    weight = rank - low
    val = sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight
    return round(val, 2)


def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def compute_market_metrics(
    postings: list[JobPosting],
    extractions_by_id: dict[str, PostingExtraction],
    target_currency: str,
    now: Optional[datetime] = None,
) -> tuple[MarketMetrics, list[str]]:
    """Deterministically compute all demand, compensation, and skill metrics in Python."""
    now_utc = now or datetime.now(timezone.utc)
    conversion_notes: set[str] = set()

    relevant_postings: list[JobPosting] = []
    for p in postings:
        ext = extractions_by_id.get(p.id)
        if ext is None or ext.is_relevant:
            relevant_postings.append(p)

    filtered_out = len(postings) - len(relevant_postings)

    recent_7d = 0
    recent_30d = 0
    employers: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    normalized_salaries: list[float] = []
    predicted_pay_count = 0

    for p in relevant_postings:
        created_dt = _parse_iso_datetime(p.created)
        if created_dt is not None:
            age_days = (now_utc - created_dt).total_seconds() / 86400.0
            if age_days <= 7.0:
                recent_7d += 1
            if age_days <= 30.0:
                recent_30d += 1

        company = (p.company or "Unknown").strip()
        if company.lower() not in {"unknown", ""}:
            employers[company] += 1

        # Count each canonicalized skill at most once per posting
        ext = extractions_by_id.get(p.id)
        if ext and ext.skills:
            unique_skills = {
                canon for s in ext.skills if (canon := canonicalize_skill(s))
            }
            for skill in unique_skills:
                skill_counts[skill] += 1

        # Compensation calculation (midpoint of disclosed min/max, normalized to annual target currency)
        sal_values: list[float] = []
        if p.salary_min is not None and p.salary_min > 0:
            val, notes = normalize_salary_to_annual(p.salary_min, p.currency, target_currency)
            sal_values.append(val)
            conversion_notes.update(notes)
        if p.salary_max is not None and p.salary_max > 0:
            val, notes = normalize_salary_to_annual(p.salary_max, p.currency, target_currency)
            sal_values.append(val)
            conversion_notes.update(notes)

        if sal_values:
            midpoint = sum(sal_values) / len(sal_values)
            normalized_salaries.append(round(midpoint, 2))
            if p.salary_is_predicted:
                predicted_pay_count += 1

    relevant_count = len(relevant_postings)
    disclosed_count = len(normalized_salaries)
    disclosed_pct = round((disclosed_count / relevant_count) * 100.0, 1) if relevant_count else 0.0

    sorted_sal = sorted(normalized_salaries)
    top_employers = [
        {"company": name, "postings": count}
        for name, count in employers.most_common(5)
    ]
    top_skills = [
        {
            "skill": name,
            "postings": count,
            "pct_of_relevant": round((count / relevant_count) * 100.0, 1) if relevant_count else 0.0,
        }
        for name, count in skill_counts.most_common(12)
    ]

    metrics = MarketMetrics(
        total_fetched=len(postings),
        relevant_count=relevant_count,
        filtered_out_count=filtered_out,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        top_employers=top_employers,
        disclosed_pay_count=disclosed_count,
        predicted_pay_count=predicted_pay_count,
        disclosed_pay_pct=disclosed_pct,
        currency=target_currency,
        salary_period="annual",
        salary_min=round(sorted_sal[0], 2) if sorted_sal else None,
        salary_p25=percentile(sorted_sal, 25),
        salary_median=percentile(sorted_sal, 50),
        salary_p75=percentile(sorted_sal, 75),
        salary_max=round(sorted_sal[-1], 2) if sorted_sal else None,
        top_skills=top_skills,
    )
    return metrics, sorted(conversion_notes)


def analyse_node(state: ScoutState) -> dict:
    """Split postings into batches for LLM extraction, then compute all metrics in Python."""
    postings = state.get("raw_postings") or []
    assumptions = list(state.get("assumptions") or [])

    target_currency = (
        state.get("currency")
        or (postings[0].currency if postings else None)
        or "USD"
    ).upper()

    if not postings:
        assumptions.append("Jobs API returned 0 postings; brief reflects empty sample.")
        empty_metrics = MarketMetrics(
            total_fetched=0,
            relevant_count=0,
            filtered_out_count=0,
            recent_7d_count=0,
            recent_30d_count=0,
            top_employers=[],
            disclosed_pay_count=0,
            predicted_pay_count=0,
            disclosed_pay_pct=0.0,
            currency=target_currency,
            top_skills=[],
        )
        return {
            "batch_extractions": [],
            "computed_metrics": empty_metrics,
            "assumptions": assumptions,
        }

    batches = split_into_batches(postings)
    if len(batches) > 1:
        assumptions.append(
            f"Split {len(postings)} postings into {len(batches)} batches (<= {BATCH_SIZE}/batch) to stay within context window."
        )

    role_context = (
        f"Target Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Seniority: {state.get('seniority') or 'Any'}\n"
        f"Work mode: {state.get('work_mode') or 'Any'}"
    )

    llm = get_structured_llm(BatchAnalysis)
    batch_results: list[BatchAnalysis] = []
    extractions_by_id: dict[str, PostingExtraction] = {}

    for idx, batch in enumerate(batches):
        compact_items = [
            {
                "posting_id": p.id,
                "title": p.title,
                "company": p.company,
                "location": p.location,
                "description": p.description[:900],
            }
            for p in batch
        ]
        try:
            analysis: BatchAnalysis = llm.invoke(
                [
                    SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
                    HumanMessage(
                        content=f"{role_context}\n\nBatch {idx} postings:\n{compact_items}"
                    ),
                ]
            )
            batch_results.append(analysis)
            for ext in analysis.extractions:
                extractions_by_id[ext.posting_id] = ext
        except Exception as exc:  # noqa: BLE001 — degrade gracefully if a batch fails
            assumptions.append(
                f"Batch {idx} LLM extraction failed ({type(exc).__name__}); treated {len(batch)} postings as relevant without extracted skills."
            )
            fallback_exts = [
                PostingExtraction(posting_id=p.id, is_relevant=True, skills=[])
                for p in batch
            ]
            batch_results.append(BatchAnalysis(batch_index=idx, extractions=fallback_exts))
            for ext in fallback_exts:
                extractions_by_id[ext.posting_id] = ext

    metrics, conversion_notes = compute_market_metrics(
        postings=postings,
        extractions_by_id=extractions_by_id,
        target_currency=target_currency,
    )
    assumptions.extend(conversion_notes)

    if metrics.predicted_pay_count > 0:
        assumptions.append(
            f"{metrics.predicted_pay_count} of {metrics.disclosed_pay_count} salary figures are Adzuna-predicted estimates rather than employer-stated pay."
        )

    return {
        "batch_extractions": batch_results,
        "computed_metrics": metrics,
        "assumptions": assumptions,
    }
