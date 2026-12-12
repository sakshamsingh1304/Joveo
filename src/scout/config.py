"""Configuration, thresholds, and primary + fallback LLM construction."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Type, TypeVar

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

# --- Search & Batching Thresholds (Explicitly documented for README & interview) ---
MIN_RELEVANT_POSTINGS = 15
MAX_FETCH_RETRIES = 2
MAX_CLARIFY_ATTEMPTS = 2
BATCH_SIZE = 150
BATCH_TRIGGER_THRESHOLD = 200

# --- Confidence Thresholds ---
# High: >= 30 relevant postings (and >= 15 salary disclosures for comp insights)
# Medium: 10-29 relevant postings (or 5-14 salary disclosures)
# Low: < 10 relevant postings (or < 5 salary disclosures)
CONFIDENCE_HIGH_POSTINGS = 30
CONFIDENCE_MEDIUM_POSTINGS = 10
CONFIDENCE_HIGH_SALARY = 15
CONFIDENCE_MEDIUM_SALARY = 5


def _build_chat_model(spec: str, temperature: float = 0.0) -> BaseChatModel:
    """Instantiate a LangChain chat model from a 'provider:model_name' spec."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid model spec '{spec}'. Expected format 'provider:model_name'."
        )
    provider, model_name = spec.split(":", 1)
    provider = provider.strip().lower()
    model_name = model_name.strip()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=temperature,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name,
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            temperature=temperature,
        )
    if provider == "groq":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            temperature=temperature,
        )
    raise ValueError(
        f"Unsupported LLM provider '{provider}'. Use gemini, groq, openai, or anthropic."
    )


def resolve_model_specs() -> tuple[str, str]:
    """Choose primary and fallback model specs from env vars or available API keys."""
    explicit_primary = (os.getenv("PRIMARY_MODEL") or "").strip()
    explicit_fallback = (os.getenv("FALLBACK_MODEL") or "").strip()
    if explicit_primary and explicit_fallback:
        return explicit_primary, explicit_fallback

    available: list[tuple[str, str]] = []
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        available.append(("gemini:gemini-3.5-flash-lite", "gemini:gemini-3-flash-preview"))
    if os.getenv("GROQ_API_KEY"):
        available.append(("groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b"))
    if os.getenv("OPENAI_API_KEY"):
        available.append(("openai:gpt-4o-mini", "openai:gpt-4o"))
    if os.getenv("ANTHROPIC_API_KEY"):
        available.append(("anthropic:claude-3-5-haiku-latest", "anthropic:claude-3-5-sonnet-latest"))

    if not available:
        raise RuntimeError(
            "No LLM API key found. Set GOOGLE_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env."
        )

    primary = explicit_primary or available[0][0]
    if explicit_fallback:
        fallback = explicit_fallback
    elif len(available) >= 2:
        fallback = available[1][0]
    else:
        fallback = available[0][1]
    return primary, fallback


@lru_cache(maxsize=4)
def get_llm_pair(temperature: float = 0.0) -> tuple[BaseChatModel, BaseChatModel]:
    """Return cached (primary_llm, fallback_llm) instances."""
    primary_spec, fallback_spec = resolve_model_specs()
    return (
        _build_chat_model(primary_spec, temperature=temperature),
        _build_chat_model(fallback_spec, temperature=temperature),
    )


def get_llm_with_fallback(temperature: float = 0.0) -> Runnable[Any, Any]:
    """Return a Runnable chat model that automatically falls back on errors/rate limits."""
    primary, fallback = get_llm_pair(temperature=temperature)
    return primary.with_fallbacks([fallback])


def get_structured_llm(schema: Type[T], temperature: float = 0.0) -> Runnable[Any, T]:
    """Return a structured-output Runnable with schema enforcement on both primary and fallback."""
    primary, fallback = get_llm_pair(temperature=temperature)
    return primary.with_structured_output(schema).with_fallbacks(
        [fallback.with_structured_output(schema)]
    )
