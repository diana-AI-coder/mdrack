"""Tests for FTS5 text search operations."""

from __future__ import annotations

from pathlib import Path

from mdrack.storage.sqlite.connection import get_connection
from mdrack.storage.sqlite.fts import FTSIndex
from mdrack.storage.sqlite.migrations import run_migrations

MIGRATIONS_DIR = Path("src/mdrack/storage/sqlite/migrations")


def _make_fts(tmp_path: Path) -> FTSIndex:
    conn = get_connection(tmp_path / "test.db")
    run_migrations(conn, MIGRATIONS_DIR)
    return FTSIndex(conn)


def _sample_chunks() -> list[dict[str, str]]:
    return [
        {
            "chunk_id": "c1",
            "file_id": "f1",
            "section_id": "s1",
            "title": "Getting Started",
            "heading_path": "Getting Started",
            "content": "This guide covers the basics of Python programming.",
        },
        {
            "chunk_id": "c2",
            "file_id": "f1",
            "section_id": "s2",
            "title": "Advanced Topics",
            "heading_path": "Advanced Topics",
            "content": "Decorators and context managers in Python.",
        },
        {
            "chunk_id": "c3",
            "file_id": "f2",
            "section_id": "s3",
            "title": "Rust Ownership",
            "heading_path": "Rust Ownership",
            "content": "Ownership is Rust's most unique feature.",
        },
    ]


def test_upsert_and_search(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    fts.upsert_chunks(_sample_chunks())

    results = fts.search("Python")
    assert len(results) == 2
    chunk_ids = {r["chunk_id"] for r in results}
    assert "c1" in chunk_ids
    assert "c2" in chunk_ids


def test_search_returns_ranked_results(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    fts.upsert_chunks(_sample_chunks())

    results = fts.search("Python")
    assert len(results) >= 2
    ranks = [r["rank"] for r in results]
    assert ranks == sorted(ranks), "Results should be ordered by rank ascending"


def test_search_no_results(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    fts.upsert_chunks(_sample_chunks())

    results = fts.search("nonexistent_xyz_12345")
    assert results == []


def test_delete_by_file(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    fts.upsert_chunks(_sample_chunks())

    fts.delete_by_file("f1")
    assert fts.count() == 1

    remaining = fts.search("Python")
    assert len(remaining) == 0


def test_rebuild(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    fts.upsert_chunks(_sample_chunks())
    initial = fts.count()
    assert initial == 3

    fts.rebuild()
    assert fts.count() == 3


def test_count(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    assert fts.count() == 0

    fts.upsert_chunks(_sample_chunks())
    assert fts.count() == 3


def test_search_special_characters(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    fts.upsert_chunks(
        [
            {
                "chunk_id": "c4",
                "file_id": "f3",
                "section_id": "s4",
                "title": "Operators",
                "heading_path": "Operators",
                "content": "Use the + and - operators for arithmetic.",
            }
        ]
    )

    results = fts.search("+ - arithmetic")
    assert len(results) == 1
    assert results[0]["chunk_id"] == "c4"


def test_search_empty_query(tmp_path: Path) -> None:
    fts = _make_fts(tmp_path)
    fts.upsert_chunks(_sample_chunks())

    assert fts.search("") == []
    assert fts.search("   ") == []
