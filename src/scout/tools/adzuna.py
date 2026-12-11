"""Adzuna Jobs API client and LangChain @tool wrapper with retries and graceful errors."""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import httpx
from langchain_core.tools import BaseTool, tool

from scout.state import JobPosting

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

SUPPORTED_COUNTRIES = {
    "gb", "us", "at", "au", "be", "br", "ca", "ch",
    "de", "es", "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
}

COUNTRY_DEFAULT_CURRENCY = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "au": "AUD",
    "ca": "CAD",
    "sg": "SGD",
    "ch": "CHF",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "mx": "MXN",
    "pl": "PLN",
    "at": "EUR",
    "be": "EUR",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "it": "EUR",
    "nl": "EUR",
}


def fetch_adzuna_page(
    what: str,
    where: str,
    country: str = "us",
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
    timeout_seconds: float = 15.0,
    max_retries: int = 3,
) -> tuple[list[JobPosting], int, Optional[str]]:
    """Fetch one page from the Adzuna API with exponential backoff on transient failures.

    Returns:
        (normalized_postings, total_api_count, error_message_if_any)
    """
    app_id = (os.getenv("ADZUNA_APP_ID") or "").strip()
    app_key = (os.getenv("ADZUNA_APP_KEY") or "").strip()
    if not app_id or not app_key:
        return [], 0, "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment."

    country_code = country.strip().lower()
    if country_code not in SUPPORTED_COUNTRIES:
        return [], 0, (
            f"Unsupported Adzuna country code '{country}'. "
            f"Supported: {sorted(SUPPORTED_COUNTRIES)}"
        )

    url = f"{ADZUNA_BASE_URL}/{country_code}/search/{max(1, page)}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what.strip(),
        "where": where.strip(),
        "results_per_page": min(max(1, results_per_page), 50),
        "max_days_old": max(1, max_days_old),
        "content-type": "application/json",
    }

    last_error: Optional[str] = None
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                response = client.get(url, params=params)

            if response.status_code == 429 or 500 <= response.status_code < 600:
                last_error = f"Adzuna HTTP {response.status_code}: {response.text[:200]}"
                if attempt < max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                return [], 0, last_error

            if response.status_code != 200:
                return [], 0, f"Adzuna HTTP {response.status_code}: {response.text[:200]}"

            payload = response.json()
            raw_results = payload.get("results") or []
            total_count = int(payload.get("count") or len(raw_results))
            default_currency = COUNTRY_DEFAULT_CURRENCY.get(country_code, "USD")

            postings: list[JobPosting] = []
            for item in raw_results:
                company_name = (item.get("company") or {}).get("display_name") or "Unknown"
                location_name = (item.get("location") or {}).get("display_name") or where
                postings.append(
                    JobPosting(
                        id=str(item.get("id") or ""),
                        title=(item.get("title") or "").strip() or what,
                        company=company_name.strip(),
                        location=location_name.strip(),
                        created=item.get("created"),
                        salary_min=item.get("salary_min"),
                        salary_max=item.get("salary_max"),
                        salary_is_predicted=bool(int(item.get("salary_is_predicted") or 0))
                        if str(item.get("salary_is_predicted", "0")).isdigit()
                        else bool(item.get("salary_is_predicted")),
                        currency=default_currency,
                        description=(item.get("description") or "").strip(),
                        redirect_url=item.get("redirect_url"),
                    )
                )
            return postings, total_count, None

        except (httpx.TimeoutException, httpx.RequestError) as exc:
            last_error = f"Adzuna network/timeout error: {exc}"
            if attempt < max_retries - 1:
                time.sleep(2**attempt)
                continue

    return [], 0, last_error or "Unknown Adzuna API error."


def make_adzuna_search_tool(collected_buffer: list[JobPosting]) -> BaseTool:
    """Create an Adzuna @tool bound to a per-node buffer so full postings avoid bloating LLM context."""

    @tool
    def search_adzuna_jobs(
        what: str,
        where: str,
        country: str = "us",
        max_days_old: int = 30,
        page: int = 1,
        results_per_page: int = 50,
    ) -> str:
        """Search real job postings on Adzuna.

        Args:
            what: Job title or keywords (e.g. 'Data Analyst').
            where: City, state, or region name (e.g. 'Bangalore' or 'Austin, Texas').
            country: Two-letter Adzuna country code ('us', 'in', 'gb', 'ca', 'au', etc.).
            max_days_old: Maximum age of postings in days (e.g. 30, 60, 90).
            page: 1-indexed page number to fetch.
            results_per_page: Number of postings per page (1 to 50).
        """
        postings, total_count, error = fetch_adzuna_page(
            what=what,
            where=where,
            country=country,
            max_days_old=max_days_old,
            page=page,
            results_per_page=results_per_page,
        )
        collected_buffer.extend(postings)
        return json.dumps(
            {
                "query": {"what": what, "where": where, "country": country, "page": page},
                "total_matching_in_adzuna": total_count,
                "fetched_this_call": len(postings),
                "buffer_total_before_dedupe": len(collected_buffer),
                "sample_titles": [p.title for p in postings[:5]],
                "error": error,
            }
        )

    return search_adzuna_jobs
