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
    print(json.dumps(data, ensure_ascii=True, indent=2))


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    root: str = typer.Option(".", "--root", help="Root folder of Markdown knowledge base."),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output."),
    pretty: bool = typer.Option(False, "--pretty", help="Human-readable output."),
    verbose: bool = typer.Option(False, "--verbose", help="Extra diagnostic details."),
    config: str | None = typer.Option(None, "--config", help="Explicit config path."),
    db: str | None = typer.Option(None, "--db", help="Explicit SQLite database path."),
    global_mode: bool = typer.Option(False, "--global", help="Use global index (~/.mdrack/)."),
) -> None:
    """MDRack — Local Markdown knowledge rack for AI agents."""
    ctx.ensure_object(dict)
    ctx.obj["root"] = root
    ctx.obj["json"] = json_output
    ctx.obj["pretty"] = pretty
    ctx.obj["verbose"] = verbose
    ctx.obj["config"] = config
    ctx.obj["db"] = db
    ctx.obj["global"] = global_mode


@app.command()
def init(
    ctx: typer.Context,
    root: str = typer.Option(".", "--root", help="Root folder."),
) -> None:
    """Initialize a local knowledge store."""
    from mdrack.config.settings import load_settings

    settings = load_settings(
        root=root, global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    config_path = settings.config_path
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

    db_path = settings.db_path

    # Initialize DB and profile
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.migrations import run_migrations

    conn = get_connection(db_path)
    from mdrack.storage.sqlite.migrations import MIGRATIONS_DIR

    run_migrations(conn, MIGRATIONS_DIR)

    # Initialize default embedding profile
    conn.execute(
        "INSERT OR IGNORE INTO embedding_profiles"
        " (profile_id, provider, model_name, dimensions)"
        " VALUES (?, ?, ?, ?)",
        ("default", "lmstudio", "qwen3-embedding-0.6b", 1024),
    )
    conn.commit()
    conn.close()

    result = {
        "ok": True,
        "command": "init",
        "store": {
            "root": str(settings.root),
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

    settings = load_settings(
        root=root, global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )

    # Ensure store exists
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    conn = get_connection(settings.db_path)
    from mdrack.storage.sqlite.migrations import MIGRATIONS_DIR

    run_migrations(conn, MIGRATIONS_DIR)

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
    offset: int = typer.Option(0, "--offset", help="Offset for pagination."),
) -> None:
    """Search indexed Markdown chunks."""
    from mdrack.config.settings import load_settings
    from mdrack.embeddings.lmstudio import LMStudioProvider
    from mdrack.search.engine import SearchEngine
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.fts import FTSIndex as FtsRepository
    from mdrack.storage.sqlite.vector import VectorIndex

    settings = load_settings(
        root=ctx.obj["root"], global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )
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
        vector_index=VectorIndex(conn),
        embedding_provider=provider,
    )

    try:
        all_results = engine.search(query, mode=mode)
        total = len(all_results)
        results = all_results[offset:offset + limit]
        from mdrack.storage.sqlite.repositories import ChunkRepository
        chunk_repo = ChunkRepository(conn)
        enriched = []
        for item in results:
            chunk = chunk_repo.get_by_id(item[0])
            enriched.append({
                "id": item[0],
                "score": round(item[1], 4),
                "content": chunk["content"] if chunk else None,
                "file_id": chunk.get("file_id") if chunk else None,
                "section_id": chunk.get("section_id") if chunk else None,
                "heading_path": chunk.get("heading_path_json") if chunk else None,
                "char_count": chunk.get("char_count") if chunk else None,
            })
        _output(ctx, {
            "ok": True,
            "command": "search",
            "query": query,
            "mode": mode,
            "total": total,
            "offset": offset,
            "limit": limit,
            "results": enriched,
        })
    except Exception as e:
        _output(ctx, {"ok": False, "error": str(e)})
    finally:
        conn.close()


@app.command()
def read(
    ctx: typer.Context,
    target: str = typer.Argument(..., help="chunk|section|file"),
    target_id: str | None = typer.Argument(None, help="ID of the chunk, section, or file."),
    context: str | None = typer.Option(None, "--context", help="Context mode (neighbors)."),
    file_id: str | None = typer.Option(None, "--file-id", help="File ID (for chunk location lookup)."),
    section_id: str | None = typer.Option(None, "--section-id", help="Section ID (for chunk location lookup)."),
    index: int | None = typer.Option(None, "--index", help="Chunk index (for chunk location lookup)."),
    offset: int = typer.Option(0, "--offset", help="Offset for pagination (read file)."),
    limit: int | None = typer.Option(None, "--limit", help="Max chunks to return (read file)."),
) -> None:
    """Read a chunk, section, or file by ID or location."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.repositories import (
        ChunkRepository,
        FileRepository,
        SectionRepository,
    )

    settings = load_settings(
        root=ctx.obj["root"], global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )
    conn = get_connection(settings.db_path)

    result: dict[str, Any] = {"ok": True, "command": "read", "target": target}

    try:
        if target == "chunk":
            repo = ChunkRepository(conn)
            if file_id is not None:
                # Location-based lookup
                chunk = repo.get_by_location(file_id, section_id, index)
                if chunk and context == "neighbors":
                    result["data"] = repo.get_neighbors(chunk["chunk_id"])
                else:
                    result["data"] = chunk
                result["id"] = chunk["chunk_id"] if chunk else None
            elif target_id:
                result["id"] = target_id
                if context == "neighbors":
                    result["data"] = repo.get_neighbors(target_id)
                else:
                    result["data"] = repo.get_by_id(target_id)
            else:
                result = {"ok": False, "error": "Provide chunk_id or --file-id for location lookup."}
        elif target == "section":
            result["id"] = target_id
            sec_repo = SectionRepository(conn)
            chunk_repo = ChunkRepository(conn)
            section = sec_repo.get_by_id(target_id)
            if section:
                chunks = chunk_repo.list_by_section(target_id)
                section["content"] = "\n\n".join(c["content"] for c in chunks)
                section["chunk_count"] = len(chunks)
            result["data"] = section
        elif target == "file":
            result["id"] = target_id
            file_repo = FileRepository(conn)
            chunk_repo = ChunkRepository(conn)
            file_data = file_repo.get_by_id(target_id)
            if file_data:
                chunks = chunk_repo.list_by_file(target_id)
                file_data["chunk_count"] = len(chunks)
                if limit is not None:
                    chunks = chunks[offset:offset + limit]
                file_data["content"] = "\n\n".join(c["content"] for c in chunks)
            result["data"] = file_data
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
    offset: int = typer.Option(0, "--offset", help="Offset for pagination."),
    limit: int = typer.Option(1000, "--limit", help="Max items to return."),
) -> None:
    """List data: files or sections."""
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection
    from mdrack.storage.sqlite.repositories import FileRepository, SectionRepository

    settings = load_settings(
        root=ctx.obj["root"], global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )
    conn = get_connection(settings.db_path)

    result: dict[str, Any] = {"ok": True, "command": "list", "target": target}

    try:
        if target == "files":
            repo = FileRepository(conn)
            result["data"] = repo.list_all(offset=offset, limit=limit)
        elif target == "sections":
            repo = SectionRepository(conn)
            if file_id:
                result["data"] = repo.list_by_file(file_id)
            else:
                result["data"] = []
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

    settings = load_settings(
        root=ctx.obj["root"], global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )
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

    settings = load_settings(
        root=ctx.obj["root"], global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )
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

    settings = load_settings(
        root=ctx.obj["root"], global_mode=ctx.obj.get("global", False),
        db_path=ctx.obj.get("db"),
        config_path=ctx.obj.get("config")
    )
    conn = get_connection(settings.db_path)

    try:
        if target == "fts":
            from mdrack.storage.sqlite.fts import FTSIndex
            fts = FTSIndex(conn)
            fts.rebuild()
            _output(ctx, {"ok": True, "command": "rebuild", "target": "fts"})
        elif target == "embeddings":
            from mdrack.embeddings.lmstudio import LMStudioProvider
            from mdrack.indexing.indexer import Indexer

            provider = LMStudioProvider(
                base_url=settings.embedding.base_url,
                model=settings.embedding.model,
                dimensions=settings.embedding.dimensions,
                batch_size=settings.embedding.batch_size,
                timeout_seconds=settings.embedding.timeout_seconds,
                query_instruction=settings.embedding.query_instruction,
            )
            indexer = Indexer(settings=settings, embedding_provider=provider)
            count = indexer.rebuild_embeddings()
            _output(ctx, {
                "ok": True,
                "command": "rebuild",
                "target": "embeddings",
                "chunks_rebuilt": count,
            })
        else:
            _output(ctx, {"ok": False, "error": f"Invalid target: {target}"})
    except Exception as e:
        _output(ctx, {"ok": False, "error": str(e)})
    finally:
        conn.close()
