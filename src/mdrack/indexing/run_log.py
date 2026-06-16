"""Index run logging — create and update index_runs records."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from mdrack.storage.sqlite.repositories import IndexRunRepository


class RunLogger:
    """Create and update index run records in SQLite."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._repo = IndexRunRepository(conn)

    def create(self, run_id: str) -> None:
        """Insert a new index run record with status 'running'."""
        self._repo.create(
            {
                "run_id": run_id,
                "status": "running",
                "files_seen": 0,
                "files_changed": 0,
                "chunks_created": 0,
                "chunks_deleted": 0,
                "embeddings_created": 0,
            }
        )

    def finish(
        self,
        run_id: str,
        *,
        status: str = "done",
        files_seen: int = 0,
        files_changed: int = 0,
        files_skipped: int = 0,
        files_failed: int = 0,
        sections_created: int = 0,
        chunks_created: int = 0,
        chunks_deleted: int = 0,
        embeddings_created: int = 0,
        error_message: str | None = None,
    ) -> None:
        """Update an index run record with final stats."""
        now = datetime.now(UTC).isoformat()
        self._repo.update(
            run_id,
            {
                "status": status,
                "finished_at": now,
                "files_seen": files_seen,
                "files_changed": files_changed,
                "chunks_created": chunks_created,
                "chunks_deleted": chunks_deleted,
                "embeddings_created": embeddings_created,
                "error_message": error_message,
            },
        )
