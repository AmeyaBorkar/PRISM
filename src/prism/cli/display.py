"""Rich console formatting for CLI output."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich.text import Text

console = Console()


def print_header(ticker: str, company_name: str) -> None:
    title = f"Prism Analysis: {ticker} ({company_name})"
    console.print(Panel(title, style="bold cyan", expand=False))


def print_stage(stage_num: int, total: int, description: str, status: str = "") -> None:
    prefix = f"[bold][{stage_num}/{total}][/bold]"
    if status == "OK":
        status_text = "[green]OK[/green]"
    elif status == "SKIP":
        status_text = "[yellow]SKIP[/yellow]"
    elif status == "FAIL":
        status_text = "[red]FAIL[/red]"
    else:
        status_text = status
    console.print(f"  {prefix} {description}  {status_text}")


def print_sub_stage(description: str, status: str, detail: str = "") -> None:
    if status == "OK":
        status_text = f"[green]{status}[/green]"
    elif status == "SKIP":
        status_text = f"[yellow]{status}[/yellow]"
    elif status == "FAIL":
        status_text = f"[red]{status}[/red]"
    else:
        status_text = status
    detail_text = f"  ({detail})" if detail else ""
    console.print(f"        {description:<40} {status_text}{detail_text}")


def print_prediction(model_name: str, direction: str, confidence: float) -> None:
    color = {"bullish": "green", "bearish": "red", "neutral": "yellow"}.get(direction, "white")
    conf_pct = f"{confidence * 100:.0f}%"
    console.print(f"        {model_name:<40} [{color}]{direction.title()}[/{color}] ({conf_pct} conf)")


def print_error(message: str) -> None:
    console.print(f"[bold red]Error:[/bold red] {message}")


def print_warning(message: str) -> None:
    console.print(f"[yellow]Warning:[/yellow] {message}")


def print_success(message: str) -> None:
    console.print(f"[bold green]{message}[/bold green]")


def create_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
    )
