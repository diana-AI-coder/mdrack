"""Root CLI application."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="mdrack",
    help="Local Markdown knowledge rack for AI agents.",
    no_args_is_help=True,
)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    root: str = typer.Option(".", "--root", help="Root folder of Markdown knowledge base."),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output."),
    pretty: bool = typer.Option(False, "--pretty", help="Human-readable output."),
    verbose: bool = typer.Option(False, "--verbose", help="Extra diagnostic details."),
) -> None:
    """MDRack — Local Markdown knowledge rack for AI agents."""
    ctx.ensure_object(dict)
    ctx.obj["root"] = root
    ctx.obj["json"] = json_output
    ctx.obj["pretty"] = pretty
    ctx.obj["verbose"] = verbose
