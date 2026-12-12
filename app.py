"""Minimal Streamlit web UI for the Talent Market Scout Agent with HITL pause/resume."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import uuid

import streamlit as st
from langgraph.types import Command

# Ensure src/ is importable when deployed on Streamlit Community Cloud without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scout.graph import build_graph  # noqa: E402
from scout.nodes.writer import render_brief_markdown  # noqa: E402


def _sync_streamlit_secrets() -> None:
    """Bridge Streamlit Cloud st.secrets into os.environ for local/cloud parity."""
    keys = (
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "PRIMARY_MODEL",
        "FALLBACK_MODEL",
    )
    try:
        for key in keys:
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # No secrets.toml locally when using .env
        pass


@st.cache_resource
def _get_compiled_graph():
    """Keep a single MemorySaver-backed graph across Streamlit reruns so threads persist."""
    return build_graph()


def _init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    if "run_result" not in st.session_state:
        st.session_state.run_result = None


def _reset_session() -> None:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.run_result = None


def main() -> None:
    st.set_page_config(
        page_title="Talent Market Scout Agent",
        page_icon="🧭",
        layout="centered",
    )
    _sync_streamlit_secrets()
    _init_session()
    graph = _get_compiled_graph()

    st.title("Talent Market Scout Agent")
    st.caption(
        "LangGraph + LangChain human-in-the-loop agent turning a hiring request "
        "into an evidence-backed market brief from live Adzuna job postings."
    )

    result = st.session_state.run_result
    is_paused = isinstance(result, dict) and "__interrupt__" in result
    is_done = isinstance(result, dict) and not is_paused and result.get("brief") is not None

    if not is_paused and not is_done:
        with st.form("intake_form"):
            col1, col2 = st.columns(2)
            with col1:
                role = st.text_input("Role *", placeholder="e.g., Data Analyst or Engineer")
            with col2:
                location = st.text_input("Location *", placeholder="e.g., Bangalore or Texas")

            with st.expander("Optional details (seniority, work mode, currency)"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    seniority = st.text_input("Seniority", placeholder="e.g., Senior")
                with c2:
                    work_mode = st.selectbox("Work mode", ["Any", "remote", "hybrid", "on-site"])
                with c3:
                    currency = st.text_input("Currency", placeholder="e.g., USD, INR")

            submitted = st.form_submit_button("Run Market Scout", type="primary")

        if submitted:
            if not role.strip() or not location.strip():
                st.error("Please enter both a role and a location.")
            else:
                _reset_session()
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                initial_state = {
                    "role": role.strip(),
                    "location": location.strip(),
                    "seniority": seniority.strip() or None,
                    "work_mode": None if work_mode == "Any" else work_mode,
                    "currency": currency.strip().upper() or None,
                }
                with st.spinner("Evaluating request and scouting job market..."):
                    try:
                        st.session_state.run_result = graph.invoke(initial_state, config=config)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Scout run failed: {exc}")

    elif is_paused:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
        reason = payload.get("reason") or "More detail is needed to run an accurate search."
        questions = payload.get("questions") or ["Please clarify your hiring request:"]
        attempt = payload.get("attempt", 1)

        st.warning(f"**Clarification Needed (Pause #{attempt})**\n\n{reason}")
        for idx, q in enumerate(questions, start=1):
            st.markdown(f"**{idx}.** {q}")

        with st.form("clarify_form"):
            answer = st.text_input(
                "Your answer",
                placeholder="e.g., Software Engineer, Austin TX, Senior level",
            )
            col_a, col_b = st.columns([2, 1])
            with col_a:
                resume_clicked = st.form_submit_button("Submit & Resume Scout", type="primary")
            with col_b:
                reset_clicked = st.form_submit_button("Start Over")

        if reset_clicked:
            _reset_session()
            st.rerun()

        if resume_clicked:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            with st.spinner("Resuming graph thread, fetching Adzuna postings, and analysing..."):
                try:
                    st.session_state.run_result = graph.invoke(
                        Command(resume=answer), config=config
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Resume failed: {exc}")

    elif is_done:
        brief = result["brief"]
        metrics = result.get("computed_metrics")
        brief_md = render_brief_markdown(brief, metrics)
        brief_json = brief.model_dump_json(indent=2)

        outlook_color = {
            "Favourable": "green",
            "Competitive": "orange",
            "Hard to fill": "red",
        }.get(brief.hiring_outlook.rating, "blue")

        st.markdown(
            f"### Hiring Outlook: :{outlook_color}[{brief.hiring_outlook.rating}]"
        )
        st.info(brief.hiring_outlook.reason)

        if metrics is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Relevant Postings", metrics.relevant_count)
            m2.metric("Last 7 Days", metrics.recent_7d_count)
            m3.metric("Pay Disclosed", f"{metrics.disclosed_pay_pct}%")
            median_str = (
                f"{metrics.salary_median:,.0f} {metrics.currency}"
                if metrics.salary_median is not None
                else "N/A"
            )
            m4.metric("Median Annual Pay", median_str)

        st.markdown(brief_md)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "Download Markdown",
                data=brief_md,
                file_name="brief.md",
                mime="text/markdown",
            )
        with d2:
            st.download_button(
                "Download JSON",
                data=brief_json,
                file_name="brief.json",
                mime="application/json",
            )
        with d3:
            if st.button("New Search"):
                _reset_session()
                st.rerun()


if __name__ == "__main__":
    main()
