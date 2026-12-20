"""MDRack MCP Server — exposes search/read/list via Model Context Protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    "mdrack",
    instructions="Local Markdown knowledge rack — search, read, and list indexed Markdown chunks.",
)


def _get_conn(root: str | None = None, global_mode: bool = False):
    from mdrack.config.settings import load_settings
    from mdrack.storage.sqlite.connection import get_connection

    settings = load_settings(root=root or ".", global_mode=global_mode)
    return get_connection(settings.db_path)


# ── Tools ──────────────────────────────────────────────────────────────────


@mcp.tool()
def status(root: str | None = None, global_mode: bool = False) -> str:
    """Show index status: file count, chunk count, last scan time.

    Args:
        root: Project root folder (default: cwd).
        global_mode: If true, use global index (~/.mdrack/).
    """
    conn = _get_conn(root, global_mode)
    from mdrack.storage.sqlite.repositories import FileRepository, ChunkRepository

    files = len(FileRepository(conn).list_all(limit=10000))
    chunks_rows = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
    scan = conn.execute("SELECT MAX(indexed_at) FROM files").fetchone()
    conn.close()
    return json.dumps(
        {
            "total_files": files,
            "total_chunks": chunks_rows[0] if chunks_rows else 0,
            "last_scan": scan[0] if scan else None,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def search(
    query: str,
    mode: str = "hybrid",
    limit: int = 5,
    root: str | None = None,
    global_mode: bool = False,
) -> str:
    """Search indexed Markdown chunks.

    Args:
        query: Search query (text or natural language).
        mode: 'text', 'semantic', or 'hybrid' (default).
        limit: Max results to return (default 5).
        root: Project root folder (default: cwd).
        global_mode: If true, use global index (~/.mdrack/).
    """
    from mdrack.config.settings import load_settings
    from mdrack.embeddings.lmstudio import LMStudioProvider
    from mdrack.search.engine import SearchEngine
    from mdrack.storage.sqlite.fts import FTSIndex
    from mdrack.storage.sqlite.vector import VectorIndex

    conn = _get_conn(root, global_mode)
    settings = load_settings(root=root or ".", global_mode=global_mode)

    provider = LMStudioProvider(
        base_url=settings.embedding.base_url,
        model=settings.embedding.model,
        dimensions=settings.embedding.dimensions,
        batch_size=settings.embedding.batch_size,
        timeout_seconds=settings.embedding.timeout_seconds,
        query_instruction=settings.embedding.query_instruction,
    )

    engine = SearchEngine(
        fts=FTSIndex(conn),
        vector_index=VectorIndex(conn),
        embedding_provider=provider,
    )
    results = engine.search(query, mode=mode, limit=limit)
    conn.close()
    return json.dumps(
        [{"chunk_id": cid, "score": round(score, 4)} for cid, score in results],
        ensure_ascii=False,
    )


@mcp.tool()
def read_chunk(
    chunk_id: str | None = None,
    file_id: str | None = None,
    section_id: str | None = None,
    index: int | None = None,
    context: bool = False,
    root: str | None = None,
    global_mode: bool = False,
) -> str:
    """Read a chunk by ID or by file/section/index location.

    Args:
        chunk_id: Chunk ID (mutually exclusive with file_id).
        file_id: File ID for location-based lookup.
        section_id: Section ID for location-based lookup.
        index: Local chunk index within section (0-based).
        context: If true, include previous/next chunk IDs.
        root: Project root folder.
        global_mode: If true, use global index (~/.mdrack/).
    """
    conn = _get_conn(root, global_mode)
    from mdrack.storage.sqlite.repositories import ChunkRepository

    repo = ChunkRepository(conn)

    if file_id is not None:
        chunk = repo.get_by_location(file_id, section_id, index)
        if context and chunk:
            data = repo.get_neighbors(chunk["chunk_id"])
        else:
            data = chunk
    elif chunk_id:
        if context:
            data = repo.get_neighbors(chunk_id)
        else:
            data = repo.get_by_id(chunk_id)
    else:
        conn.close()
        return json.dumps({"error": "Provide chunk_id or file_id."})

    conn.close()
    return json.dumps(data, ensure_ascii=False)


@mcp.tool()
def read_section(section_id: str, root: str | None = None, global_mode: bool = False) -> str:
    """Read a section with concatenated chunk content.

    Args:
        section_id: Section ID to read.
        root: Project root folder.
        global_mode: If true, use global index (~/.mdrack/).
    """
    conn = _get_conn(root, global_mode)
    from mdrack.storage.sqlite.repositories import ChunkRepository, SectionRepository

    sec = SectionRepository(conn).get_by_id(section_id)
    if sec:
        chunks = ChunkRepository(conn).list_by_section(section_id)
        sec["content"] = "\n\n".join(c["content"] for c in chunks)
        sec["chunk_count"] = len(chunks)
    conn.close()
    return json.dumps(sec, ensure_ascii=False)


@mcp.tool()
def read_file(
    file_id: str,
    offset: int = 0,
    limit: int | None = None,
    root: str | None = None,
    global_mode: bool = False,
) -> str:
    """Read a file with its chunk content.

    Args:
        file_id: File ID to read.
        offset: Start from this chunk (0-based).
        limit: Max chunks to return.
        root: Project root folder.
        global_mode: If true, use global index (~/.mdrack/).
    """
    conn = _get_conn(root, global_mode)
    from mdrack.storage.sqlite.repositories import ChunkRepository, FileRepository

    file_data = FileRepository(conn).get_by_id(file_id)
    if file_data:
        chunks = ChunkRepository(conn).list_by_file(file_id)
        file_data["chunk_count"] = len(chunks)
        if limit is not None:
            chunks = chunks[offset : offset + limit]
        file_data["content"] = "\n\n".join(c["content"] for c in chunks)
    conn.close()
    return json.dumps(file_data, ensure_ascii=False)


@mcp.tool()
def list_files(
    offset: int = 0,
    limit: int = 50,
    root: str | None = None,
    global_mode: bool = False,
) -> str:
    """List indexed files with metadata.

    Args:
        offset: Skip first N files.
        limit: Max files to return (default 50).
        root: Project root folder.
        global_mode: If true, use global index (~/.mdrack/).
    """
    conn = _get_conn(root, global_mode)
    from mdrack.storage.sqlite.repositories import FileRepository

    files = FileRepository(conn).list_all(limit=limit + offset)
    files = files[offset : offset + limit]
    conn.close()
    return json.dumps(files, ensure_ascii=False)


@mcp.tool()
def list_sections(file_id: str, root: str | None = None, global_mode: bool = False) -> str:
    """List sections for a file (without content).

    Args:
        file_id: File ID.
        root: Project root folder.
        global_mode: If true, use global index (~/.mdrack/).
    """
    conn = _get_conn(root, global_mode)
    from mdrack.storage.sqlite.repositories import SectionRepository

    sections = SectionRepository(conn).list_by_file(file_id)
    conn.close()
    return json.dumps(sections, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
