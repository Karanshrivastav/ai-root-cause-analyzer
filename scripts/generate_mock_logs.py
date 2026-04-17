#!/usr/bin/env python3
"""
scripts/generate_mock_logs.py
------------------------------
Developer utility: generate and print mock log blocks to stdout.
Useful for manually testing the log processor or copying log samples.

Usage:
    python scripts/generate_mock_logs.py
    python scripts/generate_mock_logs.py --scenario oom_kill
    python scripts/generate_mock_logs.py --scenario db_connection_pool --output logs.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console
from rich.syntax import Syntax

app = typer.Typer(help="Generate mock failure log blocks for testing.")
console = Console()


@app.command()
def main(
    scenario: str = typer.Option(
        None,
        "--scenario",
        "-s",
        help="Scenario name (run without flag to see options).",
    ),
    output: Path = typer.Option(
        None,
        "--output",
        "-o",
        help="Write logs to this file instead of stdout.",
    ),
    show_metrics: bool = typer.Option(
        False,
        "--metrics",
        "-m",
        help="Also print mock metric data points.",
    ),
) -> None:
    from app.ingestion.mock_log_generator import (
        generate_mock_logs,
        generate_mock_metrics,
        list_scenarios,
    )

    scenarios = list_scenarios()

    if scenario and scenario not in scenarios:
        console.print(f"[red]Unknown scenario:[/red] '{scenario}'\n")
        console.print("Available scenarios:")
        for k, desc in scenarios.items():
            console.print(f"  [cyan]{k}[/cyan] — {desc}")
        raise typer.Exit(1)

    if not scenario:
        console.print("\n[bold cyan]Available Failure Scenarios[/bold cyan]\n")
        for k, desc in scenarios.items():
            console.print(f"  [cyan]{k:25}[/cyan] {desc}")
        console.print(
            "\nRun with --scenario <name> to generate logs for a specific scenario.\n"
        )
        raise typer.Exit()

    logs = generate_mock_logs(scenario=scenario)

    if output:
        output.write_text(logs, encoding="utf-8")
        console.print(f"[green]✓[/green] Written to {output}  ({len(logs.splitlines())} lines)")
    else:
        console.print(f"\n[bold]Mock logs for scenario:[/bold] [cyan]{scenario}[/cyan]\n")
        syntax = Syntax(logs, "text", theme="monokai", line_numbers=True)
        console.print(syntax)

    if show_metrics:
        metrics = generate_mock_metrics(scenario=scenario)
        console.print(f"\n[bold]Mock metrics ({len(metrics)} points):[/bold]\n")
        for m in metrics[:10]:
            console.print(
                f"  [yellow]{m.timestamp.strftime('%H:%M:%S')}[/yellow]  "
                f"{m.name:<35} = [green]{m.value:.1f}[/green] {m.unit or ''}"
            )
        if len(metrics) > 10:
            console.print(f"  … and {len(metrics) - 10} more")


if __name__ == "__main__":
    app()