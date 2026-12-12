# Talent Market Scout Agent — Design Write-Up

## 1. Architecture (Graph & State)

The agent is implemented as an explicit 7-node LangGraph `StateGraph` (`src/scout/graph.py`) sharing a single typed `ScoutState` (`TypedDict` in `src/scout/state.py`) and Pydantic v2 models for validated inputs/outputs:

- **Nodes:** `intake` → (conditional) `clarify` → `plan_search` → `fetch_postings` → (conditional) `broaden_search` → `analyse` → `write_brief`.

```mermaid
graph TD
    __start__([__start__]) --> intake(intake)
    intake -. clear=False .-> clarify(clarify)
    intake -. clear=True .-> plan_search(plan_search)
    clarify -. "vague & attempts<2" .-> clarify
    clarify -. resolved .-> plan_search
    plan_search --> fetch_postings(fetch_postings)
    fetch_postings -. "<15 & retries<=2" .-> broaden_search(broaden_search)
    fetch_postings -. enough or max retries .-> analyse(analyse)
    broaden_search --> fetch_postings
    analyse --> write_brief(write_brief)
    write_brief --> __end__([__end__])
```
- **Two explicit routing decisions in the graph:**
  1. `route_after_intake`: inspects `is_request_clear` to either pause at `clarify` (e.g., `"Engineer"` in `"Texas"`) or go straight to `plan_search` (e.g., `"Data Analyst"` in `"Bangalore"`).
  2. `route_after_fetch`: checks whether `len(raw_postings) < MIN_RELEVANT_POSTINGS (15)` and `fetch_attempts <= MAX_FETCH_RETRIES (2)`. If so, it routes to `broaden_search` (widening `max_days_old`, title variants, and eventually location) and loops back to `fetch_postings`; after 2 retries, it proceeds to `analyse` with whatever data was collected and notes the shortfall.
- **Separation of responsibilities:** Tool-calling message history stays encapsulated inside `fetch_postings` (`make_adzuna_search_tool` writes full `JobPosting` objects to a local buffer while returning compact summaries to the model). All numerical calculations (counts, recency, percentiles, disclosure rate, per-posting skill deduplication) run deterministically in Python (`src/scout/nodes/analyser.py`) so no numbers are invented by the LLM.

## 2. Human-in-the-Loop (Pause & Resume)

The HITL pause lives inside `clarify_node` (`src/scout/nodes/clarify.py`) using LangGraph's `interrupt()` primitive paired with a `MemorySaver` checkpointer:

1. When `intake` flags ambiguity, `clarify_node` calls `interrupt({"questions": ..., "reason": ..., "attempt": ...})`, checkpointing the full `ScoutState` under the active `thread_id`.
2. The caller (`main.py`) detects `__interrupt__` in the returned state, displays the 1–3 targeted questions, collects the user's reply, and resumes the exact checkpoint via `graph.invoke(Command(resume=answer), config={"configurable": {"thread_id": ...}})`.
3. **Vague-answer handling:** `ClarificationResolution` interprets the reply. If completely non-responsive (e.g., blank or `"not sure"`) and `clarify_attempts < 2`, `route_after_clarify` loops back to `clarify` once for a single follow-up. After 2 attempts—or when the user gives an open-ended preference like `"you pick"`—the node selects a sensible default, records it explicitly in `assumptions`, and advances to `plan_search`.

## 3. Honest Failure Modes

1. **Adzuna salary quality & unit ambiguity:** Some listings omit pay, report Adzuna-predicted estimates (`salary_is_predicted=True`), or encode hourly/monthly numbers in annual fields. Heuristic thresholds (`<= 250` hourly in USD, `<= 150,000` monthly in INR) can misclassify edge-case stipends or part-time contracts; we mitigate this by logging all conversions and predicted-pay counts in `run_notes`.
2. **LLM batch extraction omissions or drift:** On dense batches (150 postings), an LLM may occasionally skip a `posting_id` or fail to merge an uncommon skill alias (`"PowerBI"` vs `"Microsoft Power BI"`). We guard with a deterministic `SKILL_ALIASES` map, per-posting `set()` deduplication, and safe per-batch `try/except` fallback so malformed output never crashes the run.
3. **Narrow/niche market recall & Adzuna snippet truncation:** Adzuna indexes fewer listings for hyper-local or specialized roles in smaller markets, and its search API returns truncated ~500-character description snippets rather than full job descriptions—meaning skill percentages reflect skills surfaced in snippets rather than full JDs. Even after 2 broadening retries, sample size can stay below 10 postings; our confidence-tag guardrails (`_enforce_insight_confidence`) prevent the LLM from claiming `High` confidence on thin samples.
4. **Tool-calling loop latency:** Letting the LLM orchestrate multi-page `@tool` calls adds 1–3 extra model round-trips compared to hardcoded pagination, though it gives the agent flexibility to adapt variants mid-fetch.

## 4. What's Next (With More Time)

- **Parallel batching via LangGraph `Send` API:** Fan out `> 200` posting batches concurrently instead of sequentially to cut end-to-end latency on large markets.
- **Persistent checkpointer & LangGraph `Store`:** Swap `MemorySaver` for `SqliteSaver`/`PostgresSaver` and add a `Store` namespace to remember a CSM's preferred currency and default seniority across threads.
- **Optional Plan-Approval Pause & Minimal Web UI:** Add a second `interrupt()` before `fetch_postings` so CSMs can tweak title variants/date ranges in a lightweight Streamlit or Gradio app.
