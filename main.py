"""CLI entrypoint for running the Talent Market Scout Agent with HITL pause/resume."""

from __future__ import annotations

import argparse
import uuid

from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel

from scout.graph import build_graph

console = Console()


def run_cli(
    role: str,
    location: str,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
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
    if brief:
        console.print("\n[bold green]Market Brief Generated[/bold green]")
        console.print(brief.model_dump_json(indent=2))
    else:
        console.print("[bold red]Run finished without producing a brief.[/bold red]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--role", required=True, help="Target role (e.g., 'Data Analyst')")
    parser.add_argument("--location", required=True, help="Target location (e.g., 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g., 'Senior')")
    parser.add_argument("--work-mode", default=None, help="Optional work mode (remote/hybrid/on-site)")
    parser.add_argument("--currency", default=None, help="Optional preferred currency (e.g., 'USD', 'INR')")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cli(
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
    )
