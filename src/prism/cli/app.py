"""Prism CLI — Typer application."""

import typer

from prism.cli.commands.analyze import analyze

app = typer.Typer(
    name="prism",
    help="AI-powered stock prediction system that analyzes stocks like a human analyst.",
    no_args_is_help=True,
)

# Register commands
app.command(name="analyze")(analyze)


@app.command()
def version() -> None:
    """Show the current version."""
    typer.echo("Prism v0.1.0")


@app.command()
def cache(
    action: str = typer.Argument("stats", help="Action: stats, clear"),
) -> None:
    """Manage the data cache."""
    from prism.core.config import load_config
    from prism.data.cache.manager import CacheManager

    config = load_config()
    manager = CacheManager(config.cache)

    if action == "stats":
        stats = manager.stats()
        typer.echo(f"Cache entries: {stats['total_entries']}")
        typer.echo(f"Total accesses: {stats['total_accesses']}")
        typer.echo(f"Oldest entry: {stats['oldest_entry'] or 'N/A'}")
    elif action == "clear":
        cleared = manager.clear()
        typer.echo(f"Cleared {cleared} cache entries.")
    else:
        typer.echo(f"Unknown action: {action}. Use 'stats' or 'clear'.")
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
