# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief a Customer Success Manager can hand directly to a client: how many jobs are open, what they pay, which skills employers want, and how hard the role is to hire.

---

## Architecture Overview

The agent runs as an explicit LangGraph `StateGraph` backed by a `MemorySaver` checkpointer:

```text
START ──▶ intake ──[clear?]──▶ no ──▶ clarify (interrupt / Command(resume=...))
                      │                  │ (at most 1 re-ask if vague)
                     yes ◀───────────────┘
                      ▼
                 plan_search ──▶ fetch_postings (@tool bound to LLM + dedupe)
                                       │
                              [enough postings?]
                                  │          │
                      too few (≤2 retries)   yes / retries exhausted
                                  ▼          ▼
                           broaden_search   analyse (batched LLM extraction + Python math)
                                  │          │
                                  └──────────┴──▶ write_brief (Pydantic JSON + Markdown) ──▶ END
```

### Key Design Choices
- **Numbers computed in Python, not by the LLM:** Counts, recency windows (7d / 30d), pay disclosure rate, hourly/monthly-to-annual normalization, median, and middle 50% (P25–P75) are computed deterministically in `src/scout/nodes/analyser.py`. The LLM is used strictly for ambiguity triage, tool orchestration, relevance/skill extraction, and writing client-ready prose.
- **Per-node tool buffer:** The Adzuna `@tool` (`search_adzuna_jobs`) returns a compact JSON summary to the tool-calling model while appending full `JobPosting` objects to a per-node buffer. This prevents long job descriptions from flooding the tool-calling loop's context window.
- **Batched extraction (> 200 postings):** Postings are split into batches of up to 150 whenever total volume exceeds 200, extracted via Pydantic `BatchAnalysis`, canonicalized via `SKILL_ALIASES` (e.g., `Postgres` → `PostgreSQL`), and counted at most once per posting.
- **Primary + Fallback LLM:** Configured via `.with_fallbacks(...)` in `src/scout/config.py`, supporting Google Gemini (`gemini-3.5-flash-lite`), Groq (`openai/gpt-oss-120b`), OpenAI, and Anthropic.

---

## Confidence Tag Thresholds

Every insight in the brief carries a `High`, `Medium`, or `Low` confidence tag enforced deterministically in `src/scout/nodes/writer.py`:

| Insight Type | High | Medium | Low | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Volume / Demand / Skills** (`relevant_count`) | `≥ 30` postings | `10–29` postings | `< 10` postings | 30+ postings provide stable skill frequency rankings and employer spread; `< 10` is directional only. |
| **Compensation** (`disclosed_pay_count`) | `≥ 15` disclosed | `5–14` disclosed | `< 5` disclosed | Because many ads omit pay, quartiles/medians need at least 15 salary points to avoid single-outlier distortion. |

---

## Setup & Installation

### 1. Prerequisites
- Python `3.11+`
- Free **Adzuna API** credentials (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`) from [developer.adzuna.com](https://developer.adzuna.com/)
- At least one LLM API key (`GOOGLE_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`)

### 2. Install
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### 3. Configure `.env`
```bash
cp .env.example .env
```
Fill in your keys in `.env` (never commit `.env`):
```dotenv
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
GOOGLE_API_KEY=your_google_api_key
# Optional second key for free cross-provider fallback:
GROQ_API_KEY=your_groq_api_key
```

---

## How to Run

### Clear Request (skips clarifying pause)
```bash
python main.py --role "Data Analyst" --location "Bangalore" --out-dir samples/clear_data_analyst_bangalore
```

### Ambiguous Request (triggers HITL `interrupt()` pause and resumes on same thread)
```bash
python main.py --role "Engineer" --location "Texas" --out-dir samples/ambiguous_engineer_texas
```

### Optional Flags
```bash
python main.py --role "Backend Engineer" --location "London" --seniority "Senior" --work-mode "hybrid" --currency "GBP"
```

### Run the Web UI (Streamlit)
```bash
pip install -e ".[ui]"
streamlit run app.py
```

### Deploy on Streamlit Community Cloud (Free)
1. Push this repo to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) → **Create app** → select your repo, branch `main`, and main file path `app.py`.
3. Under **Advanced settings → Secrets**, paste your `.env` keys (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`, `PRIMARY_MODEL`, `FALLBACK_MODEL`).
4. Click **Deploy** to get a live public URL that handles the HITL `interrupt()` pause and `Command(resume=...)` across browser reruns.

### Run Tests (offline, mocked LLM & Adzuna)
```bash
pytest -v
```

---

## Known Limitations

1. **Adzuna salary data inconsistencies:** Adzuna sometimes attaches `salary_is_predicted` estimates or mixes hourly/monthly figures into annual fields. The analyser uses currency-aware threshold heuristics (`normalize_salary_to_annual`) and logs every assumption and predicted-salary count in `run_notes`.
2. **Static FX conversion table:** Cross-currency normalization (when a user requests a display currency different from the job country's currency) uses static reference rates in `analyser.py` rather than live FX rates.
3. **In-memory checkpointer (`MemorySaver`):** Thread state is stored in memory for single-process CLI execution; restarting the process loses paused thread state (upgradable to `SqliteSaver` / `PostgresSaver` without graph changes).
4. **Adzuna geographic coverage:** Supported across 19 Adzuna countries (`us`, `in`, `gb`, `ca`, `au`, etc.); unsupported countries fall back or report an explicit API error in `run_notes`.
