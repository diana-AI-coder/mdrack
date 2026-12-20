"""CRUD repository classes for MDRack SQLite storage."""

from __future__ import annotations

import sqlite3
from typing import Any


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """Convert a sqlite3.Row to a plain dict, or return None."""
    if row is None:
        return None
    return dict(row)


def _insert(
    conn: sqlite3.Connection,
    table: str,
    record: dict[str, Any],
    *,
    on_conflict: str | None = None,
    update_cols: list[str] | None = None,
) -> None:
    """Insert a record, omitting keys with None values so SQL DEFAULTs apply.

    When *on_conflict* is provided (e.g. ``"file_id"``), an
    ``ON CONFLICT(pk) DO UPDATE SET ...`` clause is appended using
    *update_cols* (defaults to all provided columns).
    """
    provided = {k: v for k, v in record.items() if v is not None}
    if not provided:
        return
    col_names = ", ".join(provided)
    val_placeholders = ", ".join("?" for _ in provided)
    sql = f"INSERT INTO {table} ({col_names}) VALUES ({val_placeholders})"

    if on_conflict and update_cols is None:
        update_cols = list(provided)
    if on_conflict and update_cols:
        set_clause = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
        sql += f" ON CONFLICT({on_conflict}) DO UPDATE SET {set_clause}"

    conn.execute(sql, list(provided.values()))
    conn.commit()


class FileRepository:
    """CRUD operations for the files table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def upsert(self, file: dict[str, Any]) -> None:
        """Insert or replace a file record."""
        _insert(self._conn, "files", file, on_conflict="file_id")

    def get_by_id(self, file_id: str) -> dict[str, Any] | None:
        """Get a file by its primary key."""
        row = self._conn.execute(
            "SELECT * FROM files WHERE file_id = ?", (file_id,)
        ).fetchone()
        return _row_to_dict(row)

    def get_by_path(self, relative_path: str) -> dict[str, Any] | None:
        """Get a file by its relative_path."""
        row = self._conn.execute(
            "SELECT * FROM files WHERE relative_path = ?", (relative_path,)
        ).fetchone()
        return _row_to_dict(row)

    def list_all(self, offset: int = 0, limit: int = 1000) -> list[dict[str, Any]]:
        """List all files with pagination."""
        rows = self._conn.execute(
            "SELECT * FROM files ORDER BY file_id LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        """Return total number of files."""
        row = self._conn.execute("SELECT COUNT(*) FROM files").fetchone()
        return row[0] if row else 0

    def mark_deleted(self, file_id: str) -> None:
        """Set a file's status to 'deleted'."""
        self._conn.execute(
            "UPDATE files SET status = 'deleted' WHERE file_id = ?", (file_id,)
        )
        self._conn.commit()


class SectionRepository:
    """CRUD operations for the sections table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def upsert(self, section: dict[str, Any]) -> None:
        """Insert or replace a section record."""
        _insert(self._conn, "sections", section, on_conflict="section_id")

    def get_by_id(self, section_id: str) -> dict[str, Any] | None:
        """Get a section by its primary key."""
        row = self._conn.execute(
            "SELECT * FROM sections WHERE section_id = ?", (section_id,)
        ).fetchone()
        return _row_to_dict(row)

    def list_by_file(self, file_id: str) -> list[dict[str, Any]]:
        """List all sections belonging to a file."""
        rows = self._conn.execute(
            "SELECT * FROM sections WHERE file_id = ? ORDER BY section_index",
            (file_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        """Return total number of sections."""
        row = self._conn.execute("SELECT COUNT(*) FROM sections").fetchone()
        return row[0] if row else 0


class ChunkRepository:
    """CRUD operations for the chunks table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def upsert(self, chunk: dict[str, Any]) -> None:
        """Insert or replace a chunk record."""
        _insert(self._conn, "chunks", chunk, on_conflict="chunk_id")

    def get_by_id(self, chunk_id: str) -> dict[str, Any] | None:
        """Get a chunk by its primary key."""
        row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        return _row_to_dict(row)

    def list_by_file(self, file_id: str) -> list[dict[str, Any]]:
        """List all chunks belonging to a file."""
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE file_id = ? ORDER BY chunk_index",
            (file_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def list_by_section(self, section_id: str) -> list[dict[str, Any]]:
        """List all chunks belonging to a section."""
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE section_id = ? ORDER BY chunk_index",
            (section_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_by_location(
        self,
        file_id: str,
        section_id: str | None = None,
        index: int | None = None,
    ) -> dict[str, Any] | None:
        """Get a chunk by file_id, optional section_id, and optional chunk_index."""
        if section_id is not None and index is not None:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE file_id = ? AND section_id = ? "
                "ORDER BY chunk_index LIMIT 1 OFFSET ?",
                (file_id, section_id, index),
            ).fetchone()
        elif section_id is not None:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE file_id = ? AND section_id = ? ORDER BY chunk_index LIMIT 1",
                (file_id, section_id),
            ).fetchone()
        elif index is not None:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE file_id = ? AND chunk_index = ?",
                (file_id, index),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE file_id = ? ORDER BY chunk_index LIMIT 1",
                (file_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_neighbors(self, chunk_id: str) -> dict[str, Any]:
        """Get the chunk, its previous neighbor, and its next neighbor.

        Returns {"previous": dict|None, "current": dict, "next": dict|None}.
        Raises KeyError if chunk_id does not exist.
        """
        current = self.get_by_id(chunk_id)
        if current is None:
            raise KeyError(f"Chunk not found: {chunk_id}")

        prev_id = current.get("previous_chunk_id")
        next_id = current.get("next_chunk_id")

        return {
            "previous": self.get_by_id(prev_id) if prev_id else None,
            "current": current,
            "next": self.get_by_id(next_id) if next_id else None,
        }

    def count(self) -> int:
        """Return total number of chunks."""
        row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return row[0] if row else 0

    def delete_by_file(self, file_id: str) -> None:
        """Delete all chunks belonging to a file."""
        self._conn.execute(
            "DELETE FROM chunks WHERE file_id = ?", (file_id,)
        )
        self._conn.commit()


class ChunkEmbeddingRepository:
    """CRUD operations for the chunk_embeddings table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def upsert(self, embedding: dict[str, Any]) -> None:
        """Insert or replace a chunk embedding record."""
        _insert(
            self._conn,
            "chunk_embeddings",
            embedding,
            on_conflict="chunk_id, profile_id",
        )

    def get_by_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        """Get the embedding for a chunk (first profile if multiple exist)."""
        row = self._conn.execute(
            "SELECT * FROM chunk_embeddings WHERE chunk_id = ? LIMIT 1",
            (chunk_id,),
        ).fetchone()
        return _row_to_dict(row)

    def count(self) -> int:
        """Return total number of chunk embeddings."""
        row = self._conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()
        return row[0] if row else 0


class IndexRunRepository:
    """CRUD operations for the index_runs table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def create(self, run: dict[str, Any]) -> None:
        """Insert a new index run record."""
        _insert(self._conn, "index_runs", run)

    def update(self, run_id: str, data: dict[str, Any]) -> None:
        """Update an existing index run record."""
        if not data:
            return
        set_parts = ", ".join(f"{k} = ?" for k in data)
        values = list(data.values()) + [run_id]
        self._conn.execute(
            f"UPDATE index_runs SET {set_parts} WHERE run_id = ?",
            values,
        )
        self._conn.commit()

    def get(self, run_id: str) -> dict[str, Any] | None:
        """Get an index run by its primary key."""
        row = self._conn.execute(
            "SELECT * FROM index_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return _row_to_dict(row)
