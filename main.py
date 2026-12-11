"""CLI entrypoint for running the Talent Market Scout Agent with HITL pause/resume."""

from __future__ import annotations

import argparse
from pathlib import Path
import uuid

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from scout.graph import build_graph
from scout.nodes.writer import render_brief_markdown

console = Console()


def save_run_outputs(
    out_dir: Path,
    brief_json: str,
    brief_md: str,
    qa_history: list[dict[str, str]],
    clarity_reason: str,
) -> None:
    """Persist brief.json, brief.md, and run_log.md to the target output directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(brief_json + "\n", encoding="utf-8")
    (out_dir / "brief.md").write_text(brief_md, encoding="utf-8")

    log_lines = [
        "# Clarification & Execution Log",
        "",
        f"**Initial Clarity Assessment:** {clarity_reason or 'N/A'}",
        "",
    ]
    if qa_history:
        log_lines.append("## Questions Asked (HITL Pause)")
        for idx, qa in enumerate(qa_history, start=1):
            log_lines.append(f"{idx}. **Questions:** {qa.get('questions', '')}")
            log_lines.append(f"   **User Answer:** {qa.get('answer', '')}")
    else:
        log_lines.append("## Questions Asked (HITL Pause)\nNone — request was clear, so the clarify pause was skipped.")

    (out_dir / "run_log.md").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


def run_cli(
    role: str,
    location: str,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
    out_dir: str | None = None,
) -> None:
    """Invoke the compiled LangGraph app and handle any interrupt() pauses interactively."""
    graph = build_graph()
    thread_id = f"scout-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
    }

    console.print(Panel.fit(f"Starting Talent Market Scout\nRole: {role} | Location: {location}"))
    result = graph.invoke(initial_state, config=config)

    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        payload = interrupts[0].value if interrupts else {}
        questions = payload.get("questions") or ["Please clarify your hiring request:"]
        reason = payload.get("reason") or "More detail is needed to run an accurate search."

        console.print(f"\n[bold yellow]Clarification Needed[/bold yellow] ({reason})")
        for idx, q in enumerate(questions, start=1):
            console.print(f"  {idx}. {q}")

        answer = console.input("\n[bold cyan]Your answer:[/bold cyan] ")
        result = graph.invoke(Command(resume=answer), config=config)

    brief = result.get("brief")
    metrics = result.get("computed_metrics")
    if brief:
        brief_json = brief.model_dump_json(indent=2)
        brief_md = render_brief_markdown(brief, metrics)
        console.print("\n[bold green]Market Brief Generated[/bold green]\n")
        console.print(Markdown(brief_md))
        if out_dir:
            save_run_outputs(
                Path(out_dir),
                brief_json=brief_json,
                brief_md=brief_md,
                qa_history=brief.run_notes.qa_history,
                clarity_reason=result.get("clarity_reason", ""),
            )
            console.print(f"\n[dim]Saved brief.json, brief.md, and run_log.md to {out_dir}[/dim]")
    else:
        console.print("[bold red]Run finished without producing a brief.[/bold red]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--role", required=True, help="Target role (e.g., 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g., 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g., 'Senior')")
    parser.add_argument("--work-mode", default=None, help="Optional work mode (remote/hybrid/on-site)")
    parser.add_argument("--currency", default=None, help="Optional preferred currency (e.g., 'USD', 'INR')")
    parser.add_argument("--out-dir", default=None, help="Directory to save brief.json, brief.md, and run_log.md")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cli(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        out_dir=args.out_dir,
    )
