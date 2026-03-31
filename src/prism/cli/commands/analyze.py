"""The main analyze command — launches the dynamic agent."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from prism.cli.display import console, print_error, print_success

app = typer.Typer()


@app.command()
def analyze(
    company: str = typer.Argument(..., help="Company name or ticker symbol (e.g., 'Apple' or 'AAPL')"),
    horizon: int = typer.Option(30, "--horizon", "-h", help="Prediction horizon in days"),
    output_format: str = typer.Option("markdown", "--format", "-f", help="Report format: markdown, html, json"),
    output_file: Optional[Path] = typer.Option(None, "--output", "-o", help="Save report to file"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed progress"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass cache, fetch fresh data"),
) -> None:
    """Analyze a company and predict stock price movement."""
    from prism.core.config import load_config
    from prism.pipeline.orchestrator import PipelineOrchestrator

    try:
        config = load_config()
        if no_cache:
            config.cache.enabled = False

        orchestrator = PipelineOrchestrator(config)
        report = orchestrator.run(
            query=company,
            horizon_days=horizon,
            verbose=verbose,
        )

        # Render report
        from prism.reporting.generator import ReportGenerator

        generator = ReportGenerator(config)
        rendered = generator.render(report, format=output_format)

        if output_file:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(rendered, encoding="utf-8")
            print_success(f"\nReport saved to: {output_file}")
        else:
            reports_dir = Path("reports")
            reports_dir.mkdir(exist_ok=True)
            ext = {"markdown": "md", "html": "html", "json": "json"}.get(output_format, "md")
            default_path = reports_dir / f"{report.ticker}_{report.generated_at.strftime('%Y-%m-%d')}.{ext}"
            default_path.write_text(rendered, encoding="utf-8")
            print_success(f"\nReport saved to: {default_path}")
            console.print()
            if output_format == "markdown":
                from rich.markdown import Markdown
                console.print(Markdown(rendered))

    except Exception as e:
        print_error(str(e))
        if verbose:
            console.print_exception()
        raise typer.Exit(code=1)
