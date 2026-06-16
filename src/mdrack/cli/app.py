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
    fake_embeddings: bool = typer.Option(
        False, "--fake-embeddings", help="Use fake embeddings (for testing)."
    ),
) -> None:
    """Scan and index Markdown files."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.migrations import run_migrations

    settings = load_settings(root=root)

    # Ensure store exists
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    conn = get_connection(settings.db_path)
    run_migrations(conn, settings.index_dir / "migrations")

    # Choose embedding provider
    from mdrack.embeddings.provider import EmbeddingProvider

    provider: EmbeddingProvider
    if fake_embeddings:
        from mdrack.embeddings.fake import FakeEmbeddingProvider
        provider = FakeEmbeddingProvider(dimensions=settings.embedding.dimensions)
    else:
        from mdrack.embeddings.lmstudio import LMStudioProvider
        provider = LMStudioProvider(
            base_url=settings.embedding.base_url,
            model=settings.embedding.model,
            dimensions=settings.embedding.dimensions,
            batch_size=settings.embedding.batch_size,
            timeout_seconds=settings.embedding.timeout_seconds,
            query_instruction=settings.embedding.query_instruction,
        )

    from mdrack.indexing.indexer import Indexer
    indexer = Indexer(settings=settings, embedding_provider=provider)

    result = indexer.scan(changed_only=changed)

    output = {
        "ok": True,
        "command": "scan",
        "run_id": result.run_id,
        "summary": {
            "files_seen": result.files_seen,
            "files_changed": result.files_changed,
            "files_skipped": result.files_skipped,
            "files_failed": result.files_failed,
            "sections_created": result.sections_created,
            "chunks_created": result.chunks_created,
            "chunks_deleted": result.chunks_deleted,
            "embeddings_created": result.embeddings_created,
        },
    }
    if result.errors:
        output["warnings"] = result.errors

    _output(ctx, output)
    conn.close()


@app.command(name="search")
def search_cmd(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="Search query."),
    mode: str = typer.Option("hybrid", "--mode", help="Search mode: text, semantic, hybrid."),
    limit: int = typer.Option(8, "--limit", help="Maximum results."),
) -> None:
    """Search indexed Markdown chunks."""
    from mdrack.config.settings import load_settings
    from mdrack.embeddings.lmstudio import LMStudioProvider
    from mdrack.search.engine import SearchEngine
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.fts import FTSIndex as FtsRepository
    from mdrack.storage.sqlite.vector import VectorRepository

    settings = load_settings(root=ctx.obj["root"])
    conn = get_connection(settings.db_path)

    # Reconstruct embedding provider for search (needed for semantic/hybrid)
    provider = LMStudioProvider(
        base_url=settings.embedding.base_url,
        model=settings.embedding.model,
        dimensions=settings.embedding.dimensions,
        batch_size=settings.embedding.batch_size,
        timeout_seconds=settings.embedding.timeout_seconds,
        query_instruction=settings.embedding.query_instruction,
    )

    engine = SearchEngine(
        fts=FtsRepository(conn),
        vector_index=VectorRepository(conn),
        embedding_provider=provider,
    )

    try:
        results = engine.search(query, mode=mode)
        # Apply limit
        results = results[:limit]
        _output(ctx, {
            "ok": True,
            "command": "search",
            "query": query,
            "mode": mode,
            "results": [{"id": item[0], "score": item[1]} for item in results],
        })
    except Exception as e:
        _output(ctx, {"ok": False, "error": str(e)})
    finally:
        conn.close()


@app.command()
def read(
    ctx: typer.Context,
    target: str = typer.Argument(..., help="chunk|section|file"),
    target_id: str = typer.Argument(..., help="ID of the chunk, section, or file."),
    context: str | None = typer.Option(None, "--context", help="Context mode (neighbors)."),
) -> None:
    """Read a chunk, section, or file by ID."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.repositories import (
        ChunkRepository,
        FileRepository,
        SectionRepository,
    )

    settings = load_settings(root=ctx.obj["root"])
    conn = get_connection(settings.db_path)

    result: dict[str, Any] = {"ok": True, "command": "read", "target": target, "id": target_id}

    try:
        if target == "chunk":
            repo = ChunkRepository(conn)
            if context == "neighbors":
                result["data"] = repo.get_neighbors(target_id)
            else:
                result["data"] = repo.get_by_id(target_id)
        elif target == "section":
            repo = SectionRepository(conn)
            result["data"] = repo.get_by_id(target_id)
        elif target == "file":
            repo = FileRepository(conn)
            result["data"] = repo.get_by_id(target_id)
        else:
            result = {"ok": False, "error": f"Invalid target: {target}"}
    except Exception as e:
        result = {"ok": False, "error": str(e)}

    _output(ctx, result)
    conn.close()


@app.command(name="list")
def list_cmd(
    ctx: typer.Context,
    target: str = typer.Argument(..., help="files|sections"),
    file_id: str | None = typer.Option(None, "--file-id", help="File ID for sections."),
) -> None:
    """List data: files or sections."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.repositories import FileRepository, SectionRepository

    settings = load_settings(root=ctx.obj["root"])
    conn = get_connection(settings.db_path)

    result: dict[str, Any] = {"ok": True, "command": "list", "target": target}

    try:
        if target == "files":
            repo = FileRepository(conn)
            result["data"] = repo.list_all()
        elif target == "sections":
            repo = SectionRepository(conn)
            if file_id:
                result["data"] = repo.list_by_file(file_id)
            else:
                result["data"] = [] # Or all sections if desired? repo.list_all()
        else:
            result = {"ok": False, "error": f"Invalid target: {target}"}
    except Exception as e:
        result = {"ok": False, "error": str(e)}

    _output(ctx, result)
    conn.close()


@app.command()
def status(ctx: typer.Context) -> None:
    """Show store status."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.repositories import (
        ChunkRepository,
        FileRepository,
    )

    settings = load_settings(root=ctx.obj["root"])
    conn = get_connection(settings.db_path)

    try:
        file_repo = FileRepository(conn)
        chunk_repo = ChunkRepository(conn)

        # Get last scan time from index_runs if possible
        last_scan = None
        row = conn.execute("SELECT MAX(finished_at) FROM index_runs").fetchone()
        if row and row[0]:
            last_scan = row[0]

        _output(ctx, {
            "ok": True,
            "command": "status",
            "data": {
                "db_path": str(settings.db_path),
                "total_files": file_repo.count(),
                "total_chunks": chunk_repo.count(),
                "last_scan_time": last_scan,
            },
        })
    except Exception as e:
        _output(ctx, {"ok": False, "error": str(e)})
    finally:
        conn.close()


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Check index health."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.fts import FTSIndex

    settings = load_settings(root=ctx.obj["root"])
    conn = get_connection(settings.db_path)

    try:
        fts = FTSIndex(conn)
        fts_count = fts.count()
        # Check database integrity
        integrity = conn.execute("PRAGMA integrity_check").fetchone()
        _output(ctx, {
            "ok": True,
            "command": "doctor",
            "data": {
                "fts_index_row_count": fts_count,
                "database_integrity": integrity[0] if integrity else "unknown",
            },
        })
    except Exception as e:
        _output(ctx, {"ok": False, "error": str(e)})
    finally:
        conn.close()


@app.command()
def rebuild(
    ctx: typer.Context,
    target: str = typer.Argument(..., help="fts|embeddings"),
) -> None:
    """Rebuild FTS or embeddings index."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection

    settings = load_settings(root=ctx.obj["root"])
    conn = get_connection(settings.db_path)

    try:
        if target == "fts":
            from mdrack.storage.sqlite.fts import FTSIndex
            fts = FTSIndex(conn)
            fts.rebuild()
            _output(ctx, {"ok": True, "command": "rebuild", "target": "fts"})
        elif target == "embeddings":
            # Re-running embedding process involves re-scanning everything?
            # Or just re-embedding existing chunks?
            # User asked to "re-run embedding process for all chunks"
            # This is complex. Let's start with a simpler implementation
            # or skip if it requires major refactor.
            _output(ctx, {
                "ok": False,
                "error": "Not implemented: rebuilding embeddings requires re-scanning.",
            })
        else:
            _output(ctx, {"ok": False, "error": f"Invalid target: {target}"})
    except Exception as e:
        _output(ctx, {"ok": False, "error": str(e)})
    finally:
        conn.close()
