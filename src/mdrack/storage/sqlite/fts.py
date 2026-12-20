"""FTS5 text search operations."""

from __future__ import annotations

import sqlite3


class FTSIndex:
    """Wrapper around the chunks_fts virtual table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def upsert_chunks(self, chunks: list[dict[str, str]]) -> None:
        """Insert or update FTS rows for chunks.

        Each chunk dict must have:
        chunk_id, file_id, section_id, title, heading_path, content.
        """
        cur = self._conn.cursor()
        for chunk in chunks:
            cur.execute(
                "DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk["chunk_id"],)
            )
            cols = "chunk_id, file_id, section_id, title, heading_path, content"
            cur.execute(
                f"INSERT INTO chunks_fts ({cols}) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    chunk["chunk_id"],
                    chunk["file_id"],
                    chunk["section_id"],
                    chunk["title"],
                    chunk["heading_path"],
                    chunk["content"],
                ),
            )
        self._conn.commit()

    def search(self, query: str, limit: int = 8) -> list[dict[str, str | float]]:
        """Search FTS and return ranked results.

        Returns list of dicts with chunk_id, file_id, section_id, rank.
        Uses BM25 ranking with column weights: title^2, heading_path^1.5.
        Falls back to OR if AND returns zero results.
        """
        if not query.strip():
            return []

        and_query = self._escape_query(query)

        try:
            rows = self._conn.execute(
                "SELECT chunk_id, file_id, section_id, rank "
                "FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts, 1.0, 1.0, 1.0, 2.0, 1.5, 1.0) "
                "LIMIT ?",
                (and_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []

        if not rows:
            or_query = self._escape_query_or(query)
            try:
                rows = self._conn.execute(
                    "SELECT chunk_id, file_id, section_id, rank "
                    "FROM chunks_fts WHERE chunks_fts MATCH ? "
                    "ORDER BY bm25(chunks_fts, 1.0, 1.0, 1.0, 2.0, 1.5, 1.0) "
                    "LIMIT ?",
                    (or_query, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []

        return [
            {
                "chunk_id": row[0],
                "file_id": row[1],
                "section_id": row[2],
                "rank": row[3],
            }
            for row in rows
        ]

    def delete_by_file(self, file_id: str) -> None:
        """Remove all FTS rows for a file."""
        self._conn.execute("DELETE FROM chunks_fts WHERE file_id = ?", (file_id,))
        self._conn.commit()

    def rebuild(self) -> None:
        """Rebuild FTS index from scratch."""
        self._conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        self._conn.commit()

    def count(self) -> int:
        """Count rows in FTS index."""
        row = self._conn.execute("SELECT count(*) FROM chunks_fts").fetchone()
        return int(row[0])

    @staticmethod
    def _escape_query(query: str) -> str:
        """Escape user query to avoid FTS5 syntax errors.

        Wraps each token in double quotes so special characters are treated
        as literal text. Adjacent quoted tokens are joined with implicit AND.
        """
        tokens = query.split()
        if not tokens:
            return '""'
        escaped = []
        for token in tokens:
            safe = token.replace('"', '""')
            escaped.append(f'"{safe}"')
        return " ".join(escaped)

    @staticmethod
    def _escape_query_or(query: str) -> str:
        """Escape user query using OR between tokens for broader recall."""
        tokens = query.split()
        if not tokens:
            return '""'
        escaped = []
        for token in tokens:
            safe = token.replace('"', '""')
            escaped.append(f'"{safe}"')
        return " OR ".join(escaped)
