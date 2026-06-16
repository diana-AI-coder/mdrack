"""SQLite vector storage with sqlite-vec or pure Python fallback."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from dataclasses import dataclass

try:
    import sqlite_vec  # type: ignore[import-not-found]

    HAS_SQLITE_VEC = True
except ImportError:
    HAS_SQLITE_VEC = False


@dataclass
class VectorItem:
    chunk_id: str
    vector: list[float]


@dataclass
class VectorHit:
    chunk_id: str
    score: float


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorIndex:
    def __init__(self, conn: sqlite3.Connection, dimensions: int = 1024) -> None:
        self._conn = conn
        self._dimensions = dimensions
        self._use_vec_ext = HAS_SQLITE_VEC
        if self._use_vec_ext:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)

    def ensure_table(self) -> None:
        """Create vector table if not exists."""
        if self._use_vec_ext:
            self._conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks "
                f"USING vec0(chunk_id TEXT PRIMARY KEY, vector FLOAT[{self._dimensions}])"
            )
        else:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS vec_chunks (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT NOT NULL UNIQUE,
                    vector_json TEXT NOT NULL
                )"""
            )
        self._conn.commit()

    def upsert(self, items: list[VectorItem]) -> None:
        """Store vectors for chunks."""
        if not items:
            return
        if self._use_vec_ext:
            for item in items:
                blob = _floats_to_blob(item.vector)
                self._conn.execute(
                    "INSERT OR REPLACE INTO vec_chunks (chunk_id, vector) VALUES (?, ?)",
                    (item.chunk_id, blob),
                )
        else:
            for item in items:
                self._conn.execute(
                    "INSERT OR REPLACE INTO vec_chunks (chunk_id, vector_json) VALUES (?, ?)",
                    (item.chunk_id, json.dumps(item.vector)),
                )
        self._conn.commit()

    def search(self, vector: list[float], limit: int = 8) -> list[VectorHit]:
        """Find nearest vectors using cosine similarity."""
        if self._use_vec_ext:
            blob = _floats_to_blob(vector)
            rows = self._conn.execute(
                "SELECT chunk_id, distance FROM vec_chunks "
                "WHERE vector MATCH ? ORDER BY distance LIMIT ?",
                (blob, limit),
            ).fetchall()
            return [
                VectorHit(chunk_id=row[0], score=1.0 - row[1]) for row in rows
            ]
        else:
            rows = self._conn.execute(
                "SELECT chunk_id, vector_json FROM vec_chunks"
            ).fetchall()
            results = [
                VectorHit(
                    chunk_id=row[0],
                    score=_cosine_similarity(vector, json.loads(row[1])),
                )
                for row in rows
            ]
            results.sort(key=lambda h: h.score, reverse=True)
            return results[:limit]

    def delete(self, chunk_ids: list[str]) -> None:
        """Remove vectors by chunk IDs."""
        if not chunk_ids:
            return
        placeholders = ",".join("?" for _ in chunk_ids)
        self._conn.execute(
            f"DELETE FROM vec_chunks WHERE chunk_id IN ({placeholders})", chunk_ids
        )
        self._conn.commit()

    def count(self) -> int:
        """Count stored vectors."""
        row = self._conn.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()
        return row[0] if row else 0

    def healthcheck(self) -> dict[str, str | int]:
        """Check vector index health."""
        return {
            "backend": "sqlite-vec" if self._use_vec_ext else "python-fallback",
            "dimensions": self._dimensions,
            "count": self.count(),
        }


def _floats_to_blob(vec: list[float]) -> bytes:
    """Convert list of floats to bytes for sqlite-vec."""
    if HAS_SQLITE_VEC and hasattr(sqlite_vec, "float32"):
        result: bytes = sqlite_vec.float32(vec)
        return result
    return struct.pack(f"{len(vec)}f", *vec)
