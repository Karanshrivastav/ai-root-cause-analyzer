#!/usr/bin/env python3
"""
scripts/ingest_incidents.py
----------------------------
CLI script to load sample (or custom) incidents into the ChromaDB vector store.

Usage:
    # Load built-in sample data
    python scripts/ingest_incidents.py

    # Load a custom JSON file
    python scripts/ingest_incidents.py --file /path/to/incidents.json

    # Clear the store before loading
    python scripts/ingest_incidents.py --clear

    # Show current store stats only
    python scripts/ingest_incidents.py --status
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import track

from app.core.logging import setup_logging
from app.models.schemas import PastIncident

setup_logging()
console = Console()
app = typer.Typer(help="Populate the ChromaDB incident knowledge base.")

DEFAULT_DATA_FILE = Path(__file__).parent.parent / "data" / "sample_incidents.json"


@app.command()
def main(
    file: Path = typer.Option(
        DEFAULT_DATA_FILE,
        "--file",
        "-f",
        help="Path to JSON file containing incidents array.",
        exists=True,
        readable=True,
    ),
    clear: bool = typer.Option(
        False,
        "--clear",
        help="Clear ALL existing incidents before ingesting.",
    ),
    status: bool = typer.Option(
        False,
        "--status",
        help="Show vector store status and exit without ingesting.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Parse and validate incidents without storing them.",
    ),
) -> None:
    """Load past incidents into ChromaDB for RAG-based retrieval."""

    # Late import so settings/env are loaded
    from rag.vector_store import get_vector_store
    from app.services.incident_service import get_incident_service

    store = get_vector_store()
    svc = get_incident_service()

    # ── Status check ─────────────────────────────────────────────────────────
    if status:
        count = store.count()
        healthy = store.is_healthy()
        console.print(f"\n[bold]ChromaDB Status[/bold]")
        console.print(f"  Healthy  : {'✅' if healthy else '❌'}")
        console.print(f"  Incidents: {count}\n")

        if count > 0:
            incidents = store.list_all()
            table = Table(title="Stored Incidents", show_lines=True)
            table.add_column("ID", style="dim", width=10)
            table.add_column("Title", style="cyan")
            table.add_column("Severity", style="yellow")
            table.add_column("Service", style="green")
            for inc in incidents:
                table.add_row(
                    inc.id[:8] + "…",
                    inc.title[:60] + ("…" if len(inc.title) > 60 else ""),
                    str(inc.severity),
                    inc.service or "-",
                )
            console.print(table)
        raise typer.Exit()

    # ── Load incidents from file ──────────────────────────────────────────────
    console.print(f"\n[bold cyan]AI Root Cause Analyzer — Incident Ingestion[/bold cyan]")
    console.print(f"Loading from: [green]{file}[/green]\n")

    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        console.print(f"[red]ERROR:[/red] Invalid JSON in {file}: {exc}")
        raise typer.Exit(1)

    if not isinstance(raw, list):
        console.print("[red]ERROR:[/red] JSON file must contain a top-level array of incidents.")
        raise typer.Exit(1)

    # Validate incidents
    incidents: list[PastIncident] = []
    errors = 0
    for i, item in enumerate(raw):
        try:
            incidents.append(PastIncident(**item))
        except Exception as exc:
            console.print(f"[yellow]WARN[/yellow] Skipping item {i}: {exc}")
            errors += 1

    console.print(f"Parsed {len(incidents)} valid incidents ({errors} skipped).\n")

    if dry_run:
        console.print("[bold green]Dry-run complete.[/bold green] No data written.")
        for inc in incidents:
            console.print(f"  ✓ [{inc.severity}] {inc.title}")
        raise typer.Exit()

    # ── Optionally clear ──────────────────────────────────────────────────────
    if clear:
        if typer.confirm("⚠️  This will delete ALL existing incidents. Continue?"):
            svc.clear_all()
            console.print("[yellow]Knowledge base cleared.[/yellow]\n")
        else:
            console.print("Aborted.")
            raise typer.Exit()

    # ── Ingest ────────────────────────────────────────────────────────────────
    console.print("[bold]Generating embeddings and storing incidents…[/bold]")
    console.print("[dim](This calls the OpenAI Embeddings API — requires OPENAI_API_KEY)[/dim]\n")

    try:
        count = svc.add_incidents_batch(incidents)
        console.print(f"\n[bold green]✅  Successfully stored {count} incidents.[/bold green]")
        console.print(f"Total in knowledge base: {store.count()}\n")
    except Exception as exc:
        console.print(f"\n[red]ERROR during ingestion:[/red] {exc}")
        console.print("Check that OPENAI_API_KEY is set correctly in your .env file.")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()