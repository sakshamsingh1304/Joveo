# 2–3 Minute Demo Walkthrough Script

**Target Duration:** ~2 minutes 40 seconds  
**Goal:** Walk through the LangGraph architecture, live HITL pause/resume, Adzuna tool calling, deterministic Python metrics, and honest edge-case handling.

---

### [0:00 – 0:30] Problem & Graph Overview
- **Say:** "Every Joveo campaign starts with a CSM answering three client questions: how many jobs are open, what they pay, and which skills to lead with. I built the Talent Market Scout Agent as an explicit 7-node LangGraph `StateGraph` (`src/scout/graph.py`) backed by `MemorySaver`."
- **Show:** Open `src/scout/graph.py` and point to `ScoutState` in `src/scout/state.py`.
- **Highlight:** "Two conditional edges control the flow: `route_after_intake` decides whether to pause for clarification, and `route_after_fetch` decides whether to broaden the search—capped at 2 retries—before moving to batched analysis."

### [0:30 – 1:15] Live Run 1: Ambiguous Request (`"Engineer, Texas"`) — HITL Pause & Resume
- **Run:**
  ```bash
  python main.py --role "Engineer" --location "Texas" --out-dir samples/ambiguous_engineer_texas
  ```
- **Say:** "Because 'Engineer' and 'Texas' are both ambiguous, `intake` routes to `clarify`, which calls LangGraph's `interrupt()`. Execution freezes and checkpoints on `thread_id`. In `main.py`, when I answer `'Software Engineer in Austin, TX'`, the CLI resumes the exact same thread with `Command(resume=...)`."
- **Point out:** "If a user gives a completely vague answer, `clarify` asks once more at most, then proceeds with a logged assumption so the graph never loops forever."

### [1:15 – 1:55] Tool Calling, Retry Loop & Batched Deterministic Analysis
- **Show:** `src/scout/tools/adzuna.py` and `src/scout/nodes/fetcher.py`.
- **Say:** "Adzuna is wrapped as a LangChain `@tool` (`search_adzuna_jobs`) bound to the model with `.bind_tools()`. A key design choice: the tool writes full `JobPosting` objects to a local buffer while returning only a compact summary to the model—preventing long descriptions from overflowing the tool-calling context window."
- **Show:** `src/scout/nodes/analyser.py`.
- **Say:** "In `analyser.py`, if there are over 200 postings, we split into batches of 150 for LLM relevance/skill extraction, then do **all math in Python**—hourly/monthly-to-annual normalization, median, middle 50% (P25–P75), and per-posting deduplicated skill counts after merging variants like `Postgres` → `PostgreSQL`."

### [1:55 – 2:35] Structured Brief Output & Clear Run (`"Data Analyst, Bangalore"`)
- **Show:** Generated `brief.md` and `brief.json` (and run `python main.py --role "Data Analyst" --location "Bangalore"` if time permits, noting it skips `clarify` completely).
- **Say:** "Finally, `writer.py` produces a Pydantic-validated `MarketBrief` (JSON + Markdown) and enforces confidence tags (`High ≥ 30`, `Medium 10–29`, `Low < 10`; `≥ 15 / 5–14 / < 5` for pay) in Python so the LLM can never invent numbers or overstate thin samples."
- **Close:** "With more time, I'd parallelize batch extraction using LangGraph's `Send` API and swap `MemorySaver` for SQLite + LangGraph `Store` to persist user currency preferences."
