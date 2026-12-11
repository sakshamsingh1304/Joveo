# Sample Runs

Generate the two required live runs once `.env` contains valid `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and an LLM API key:

1. **Clear request (skips clarifying pause):**
   ```bash
   python main.py --role "Data Analyst" --location "Bangalore" --out-dir samples/clear_data_analyst_bangalore
   ```

2. **Ambiguous request (triggers `interrupt()` pause & `Command(resume=...)`):**
   ```bash
   python main.py --role "Engineer" --location "Texas" --out-dir samples/ambiguous_engineer_texas
   ```

Each directory will contain `brief.json`, `brief.md`, and `run_log.md` (recording the clarifying questions asked and answers given).
