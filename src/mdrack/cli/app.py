"""Root CLI application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(
    name="mdrack",
    help="Local Markdown knowledge rack for AI agents.",
    no_args_is_help=True,
)


def _output(ctx: typer.Context, data: dict[str, Any]) -> None:
    """Print JSON output to stdout."""
    print(json.dumps(data, ensure_ascii=False, indent=2))


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    root: str = typer.Option(".", "--root", help="Root folder of Markdown knowledge base."),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output."),
    pretty: bool = typer.Option(False, "--pretty", help="Human-readable output."),
    verbose: bool = typer.Option(False, "--verbose", help="Extra diagnostic details."),
    config: str | None = typer.Option(None, "--config", help="Explicit config path."),
    db: str | None = typer.Option(None, "--db", help="Explicit SQLite database path."),
) -> None:
    """MDRack — Local Markdown knowledge rack for AI agents."""
    ctx.ensure_object(dict)
    ctx.obj["root"] = root
    ctx.obj["json"] = json_output
    ctx.obj["pretty"] = pretty
    ctx.obj["verbose"] = verbose
    ctx.obj["config"] = config
    ctx.obj["db"] = db


@app.command()
def init(
    ctx: typer.Context,
    root: str = typer.Option(".", "--root", help="Root folder."),
) -> None:
    """Initialize a local knowledge store."""
    root_path = Path(root).resolve()
    index_dir = root_path / ".mdrack"
    index_dir.mkdir(parents=True, exist_ok=True)

    config_path = index_dir / "config.toml"
    if not config_path.exists():
        config_path.write_text(
            "# MDRack configuration\n"
            "[markdown]\n"
            'include = ["**/*.md"]\n'
            'exclude = [".git/**", ".mdrack/**", ".venv/**", "node_modules/**"]\n'
            "\n"
            "[embedding]\n"
            'provider = "lmstudio"\n'
            'base_url = "http://localhost:1234/v1"\n'
            'model = "qwen3-embedding-0.6b"\n'
            "dimensions = 1024\n",
            encoding="utf-8",
        )

    db_path = index_dir / "index.sqlite"

    result = {
        "ok": True,
        "command": "init",
        "store": {
            "root": str(root_path),
            "index_dir": str(index_dir),
            "config_path": str(config_path),
            "db_path": str(db_path),
        },
        "schema": {"version": "0001"},
    }
    _output(ctx, result)


@app.command()
def scan(
    ctx: typer.Context,
    root: str = typer.Option(".", "--root", help="Root folder."),
    changed: bool = typer.Option(False, "--changed", help="Only process changed files."),
) -> None:
    """Scan and index Markdown files."""
    _output(ctx, {
        "ok": True,
        "command": "scan",
        "status": "not_implemented",
        "hint": "Coming in Phase 6",
    })


@app.command(name="search")
def search_cmd(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Search query."),
    mode: str = typer.Option("hybrid", "--mode", help="Search mode: text, semantic, hybrid."),
    limit: int = typer.Option(8, "--limit", help="Maximum results."),
) -> None:
    """Search indexed Markdown chunks."""
    _output(ctx, {
        "ok": True,
        "command": "search",
        "status": "not_implemented",
        "hint": "Coming in Phase 8",
    })


@app.command()
def read(
    ctx: typer.Context,
    target: str = typer.Argument(..., help="chunk|section|file"),
    target_id: str = typer.Argument(..., help="ID of the chunk, section, or file."),
    context: str | None = typer.Option(None, "--context", help="Context mode (neighbors)."),
) -> None:
    """Read a chunk, section, or file by ID."""
    _output(ctx, {
        "ok": True,
        "command": "read",
        "status": "not_implemented",
        "hint": "Coming in Phase 7",
    })


@app.command(name="files")
def files_list(
    ctx: typer.Context,
    page: int = typer.Option(0, "--page", help="Page number."),
    page_size: int = typer.Option(20, "--page-size", help="Items per page."),
) -> None:
    """List indexed files."""
    _output(ctx, {
        "ok": True,
        "command": "files list",
        "status": "not_implemented",
        "hint": "Coming in Phase 7",
    })


@app.command()
def sections(
    ctx: typer.Context,
    file_id: str = typer.Argument(..., help="File ID."),
) -> None:
    """Show section tree for a file."""
    _output(ctx, {
        "ok": True,
        "command": "sections",
        "status": "not_implemented",
        "hint": "Coming in Phase 7",
    })


@app.command()
def status(ctx: typer.Context) -> None:
    """Show store status."""
    _output(ctx, {
        "ok": True,
        "command": "status",
        "status": "not_implemented",
        "hint": "Coming in Phase 9",
    })


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check index health."""
    _output(ctx, {
        "ok": True,
        "command": "doctor",
        "status": "not_implemented",
        "hint": "Coming in Phase 9",
    })


@app.command()
def rebuild(
    ctx: typer.Context,
    target: str = typer.Argument(..., help="fts|embeddings"),
) -> None:
    """Rebuild FTS or embeddings index."""
    _output(ctx, {
        "ok": True,
        "command": "rebuild",
        "status": "not_implemented",
        "hint": "Coming in Phase 9",
    })
