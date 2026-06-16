"""Integration tests for SQLite repository classes."""

from __future__ import annotations

from pathlib import Path

import pytest

from mdrack.storage.sqlite.connection import get_connection
from mdrack.storage.sqlite.migrations import run_migrations
from mdrack.storage.sqlite.repositories import (
    ChunkEmbeddingRepository,
    ChunkRepository,
    FileRepository,
    IndexRunRepository,
    SectionRepository,
)

MIGRATIONS_DIR = Path("src/mdrack/storage/sqlite/migrations")


@pytest.fixture()
def conn(tmp_path: Path):
    """Create a temporary database with all migrations applied."""
    db = tmp_path / "test.db"
    connection = get_connection(db)
    run_migrations(connection, MIGRATIONS_DIR)
    yield connection
    connection.close()


def _file_dict(
    file_id: str = "f1", relative_path: str = "docs/readme.md", **overrides: object
) -> dict[str, object]:
    """Build a minimal file record."""
    base = {
        "file_id": file_id,
        "root_path": "/repo",
        "relative_path": relative_path,
        "filename": "readme.md",
        "title": "Readme",
        "content_hash": "abc123",
        "size_bytes": 1024,
        "mtime_ns": 0,
        "char_count": 500,
        "token_estimate": 125,
        "raw_markdown": "# Hello",
        "frontmatter_json": None,
        "status": "indexed",
        "indexed_at": "2025-01-01T00:00:00",
    }
    base.update(overrides)
    return base


def _section_dict(section_id: str = "s1", file_id: str = "f1", **overrides: object) -> dict:
    """Build a minimal section record."""
    base = {
        "section_id": section_id,
        "file_id": file_id,
        "parent_section_id": None,
        "heading_level": 2,
        "heading": "Introduction",
        "heading_path_json": '["Introduction"]',
        "start_line": 1,
        "end_line": 10,
        "char_count": 200,
        "token_estimate": 50,
        "section_index": 0,
    }
    base.update(overrides)
    return base


def _chunk_dict(
    chunk_id: str = "c1",
    file_id: str = "f1",
    section_id: str = "s1",
    **overrides: object,
) -> dict:
    """Build a minimal chunk record."""
    base = {
        "chunk_id": chunk_id,
        "file_id": file_id,
        "section_id": section_id,
        "chunk_index": 0,
        "content": "Some content here.",
        "embedding_text": "Some content here.",
        "heading_path_json": '["Introduction"]',
        "content_type": "text",
        "code_language": None,
        "start_line": 1,
        "end_line": 5,
        "char_count": 18,
        "token_estimate": 5,
        "content_hash": "ch1",
        "embedding_text_hash": "eh1",
        "previous_chunk_id": None,
        "next_chunk_id": None,
        "block_ranges_json": None,
    }
    base.update(overrides)
    return base


# ── FileRepository tests ─────────────────────────────────────────────────────


def test_file_upsert_and_get(conn) -> None:
    repo = FileRepository(conn)
    file = _file_dict()
    repo.upsert(file)

    result = repo.get_by_id("f1")
    assert result is not None
    assert result["file_id"] == "f1"
    assert result["relative_path"] == "docs/readme.md"
    assert result["title"] == "Readme"


def test_file_upsert_overwrite(conn) -> None:
    repo = FileRepository(conn)
    repo.upsert(_file_dict(title="Old Title"))
    repo.upsert(_file_dict(title="New Title"))

    result = repo.get_by_id("f1")
    assert result is not None
    assert result["title"] == "New Title"


def test_file_get_by_path(conn) -> None:
    repo = FileRepository(conn)
    repo.upsert(_file_dict(relative_path="a/b.md"))

    result = repo.get_by_path("a/b.md")
    assert result is not None
    assert result["file_id"] == "f1"


def test_file_get_by_path_not_found(conn) -> None:
    repo = FileRepository(conn)
    assert repo.get_by_path("nonexistent.md") is None


def test_file_get_by_id_not_found(conn) -> None:
    repo = FileRepository(conn)
    assert repo.get_by_id("nope") is None


def test_file_list_with_pagination(conn) -> None:
    repo = FileRepository(conn)
    for i in range(5):
        repo.upsert(_file_dict(file_id=f"f{i}", relative_path=f"doc{i}.md"))

    page1 = repo.list_all(offset=0, limit=2)
    assert len(page1) == 2

    page2 = repo.list_all(offset=2, limit=2)
    assert len(page2) == 2

    page3 = repo.list_all(offset=4, limit=2)
    assert len(page3) == 1


def test_file_list_empty(conn) -> None:
    repo = FileRepository(conn)
    assert repo.list_all() == []


def test_file_count(conn) -> None:
    repo = FileRepository(conn)
    assert repo.count() == 0
    repo.upsert(_file_dict(file_id="f1", relative_path="a.md"))
    repo.upsert(_file_dict(file_id="f2", relative_path="b.md"))
    assert repo.count() == 2


def test_file_mark_deleted(conn) -> None:
    repo = FileRepository(conn)
    repo.upsert(_file_dict())
    repo.mark_deleted("f1")

    result = repo.get_by_id("f1")
    assert result is not None
    assert result["status"] == "deleted"


def test_file_mark_deleted_nonexistent(conn) -> None:
    repo = FileRepository(conn)
    repo.mark_deleted("nope")  # should not raise


# ── SectionRepository tests ──────────────────────────────────────────────────


def test_section_upsert_and_get(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())

    repo = SectionRepository(conn)
    section = _section_dict()
    repo.upsert(section)

    result = repo.get_by_id("s1")
    assert result is not None
    assert result["heading"] == "Introduction"
    assert result["file_id"] == "f1"


def test_section_get_by_id_not_found(conn) -> None:
    repo = SectionRepository(conn)
    assert repo.get_by_id("nope") is None


def test_section_list_by_file(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())

    repo = SectionRepository(conn)
    repo.upsert(_section_dict(section_id="s1", section_index=0))
    repo.upsert(_section_dict(section_id="s2", section_index=1, heading="Body"))

    results = repo.list_by_file("f1")
    assert len(results) == 2
    assert results[0]["section_id"] == "s1"
    assert results[1]["section_id"] == "s2"


def test_section_list_by_file_empty(conn) -> None:
    repo = SectionRepository(conn)
    assert repo.list_by_file("nonexistent") == []


def test_section_count(conn) -> None:
    repo = SectionRepository(conn)
    assert repo.count() == 0
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    repo.upsert(_section_dict(section_id="s1"))
    repo.upsert(_section_dict(section_id="s2"))
    assert repo.count() == 2


# ── ChunkRepository tests ────────────────────────────────────────────────────


def test_chunk_upsert_and_get(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())

    repo = ChunkRepository(conn)
    chunk = _chunk_dict()
    repo.upsert(chunk)

    result = repo.get_by_id("c1")
    assert result is not None
    assert result["content"] == "Some content here."
    assert result["file_id"] == "f1"


def test_chunk_get_by_id_not_found(conn) -> None:
    repo = ChunkRepository(conn)
    assert repo.get_by_id("nope") is None


def test_chunk_list_by_file(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())

    repo = ChunkRepository(conn)
    repo.upsert(_chunk_dict(chunk_id="c1", chunk_index=0))
    repo.upsert(_chunk_dict(chunk_id="c2", chunk_index=1))

    results = repo.list_by_file("f1")
    assert len(results) == 2
    assert results[0]["chunk_id"] == "c1"
    assert results[1]["chunk_id"] == "c2"


def test_chunk_list_by_file_empty(conn) -> None:
    repo = ChunkRepository(conn)
    assert repo.list_by_file("nonexistent") == []


def test_chunk_list_by_section(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())
    section_repo.upsert(_section_dict(section_id="s2", heading="Other"))

    repo = ChunkRepository(conn)
    repo.upsert(_chunk_dict(chunk_id="c1", section_id="s1"))
    repo.upsert(_chunk_dict(chunk_id="c2", section_id="s1"))
    repo.upsert(_chunk_dict(chunk_id="c3", section_id="s2"))

    results = repo.list_by_section("s1")
    assert len(results) == 2
    assert all(c["section_id"] == "s1" for c in results)


def test_chunk_list_by_section_empty(conn) -> None:
    repo = ChunkRepository(conn)
    assert repo.list_by_section("nonexistent") == []


def test_chunk_get_neighbors(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())

    repo = ChunkRepository(conn)
    repo.upsert(_chunk_dict(chunk_id="c1"))
    repo.upsert(_chunk_dict(chunk_id="c2"))
    repo.upsert(_chunk_dict(chunk_id="c3"))
    # Link after all chunks exist to satisfy FK constraints
    repo.upsert(_chunk_dict(chunk_id="c1", next_chunk_id="c2"))
    repo.upsert(_chunk_dict(chunk_id="c2", previous_chunk_id="c1", next_chunk_id="c3"))
    repo.upsert(_chunk_dict(chunk_id="c3", previous_chunk_id="c2"))

    result = repo.get_neighbors("c2")
    assert result["previous"]["chunk_id"] == "c1"
    assert result["current"]["chunk_id"] == "c2"
    assert result["next"]["chunk_id"] == "c3"


def test_chunk_get_neighbors_no_previous(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())

    repo = ChunkRepository(conn)
    repo.upsert(_chunk_dict(chunk_id="c1"))
    repo.upsert(_chunk_dict(chunk_id="c2"))
    # Link after both exist
    repo.upsert(_chunk_dict(chunk_id="c1", next_chunk_id="c2"))
    repo.upsert(_chunk_dict(chunk_id="c2", previous_chunk_id="c1"))

    result = repo.get_neighbors("c2")
    assert result["previous"]["chunk_id"] == "c1"
    assert result["current"]["chunk_id"] == "c2"
    assert result["next"] is None


def test_chunk_get_neighbors_no_next(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())

    repo = ChunkRepository(conn)
    repo.upsert(_chunk_dict(chunk_id="c1"))
    repo.upsert(_chunk_dict(chunk_id="c2"))
    # Link after both exist
    repo.upsert(_chunk_dict(chunk_id="c1", next_chunk_id="c2"))
    repo.upsert(_chunk_dict(chunk_id="c2", previous_chunk_id="c1"))

    result = repo.get_neighbors("c1")
    assert result["previous"] is None
    assert result["current"]["chunk_id"] == "c1"
    assert result["next"]["chunk_id"] == "c2"


def test_chunk_get_neighbors_not_found(conn) -> None:
    repo = ChunkRepository(conn)
    with pytest.raises(KeyError):
        repo.get_neighbors("nope")


def test_chunk_count(conn) -> None:
    repo = ChunkRepository(conn)
    assert repo.count() == 0
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())
    repo.upsert(_chunk_dict(chunk_id="c1"))
    repo.upsert(_chunk_dict(chunk_id="c2"))
    assert repo.count() == 2


def test_chunk_delete_by_file(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    file_repo.upsert(_file_dict(file_id="f2", relative_path="other.md"))
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())

    repo = ChunkRepository(conn)
    repo.upsert(_chunk_dict(chunk_id="c1", file_id="f1"))
    repo.upsert(_chunk_dict(chunk_id="c2", file_id="f1"))
    repo.upsert(_chunk_dict(chunk_id="c3", file_id="f2"))

    repo.delete_by_file("f1")
    assert repo.count() == 1
    assert repo.get_by_id("c3") is not None


# ── ChunkEmbeddingRepository tests ───────────────────────────────────────────


def test_chunk_embedding_upsert(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())
    chunk_repo = ChunkRepository(conn)
    chunk_repo.upsert(_chunk_dict())

    # Insert a profile first (required by FK)
    conn.execute(
        "INSERT INTO embedding_profiles (profile_id, model_name) VALUES (?, ?)",
        ("p1", "test-model"),
    )
    conn.commit()

    repo = ChunkEmbeddingRepository(conn)
    embedding = {
        "chunk_id": "c1",
        "profile_id": "p1",
        "vector_rowid": "vec_001",
        "content_hash": "abc",
        "embedding_text_hash": "def",
        "embedded_at": "2025-01-01T00:00:00",
        "status": "ready",
    }
    repo.upsert(embedding)

    result = repo.get_by_chunk("c1")
    assert result is not None
    assert result["chunk_id"] == "c1"
    assert result["profile_id"] == "p1"
    assert result["status"] == "ready"


def test_chunk_embedding_upsert_overwrite(conn) -> None:
    file_repo = FileRepository(conn)
    file_repo.upsert(_file_dict())
    section_repo = SectionRepository(conn)
    section_repo.upsert(_section_dict())
    chunk_repo = ChunkRepository(conn)
    chunk_repo.upsert(_chunk_dict())

    conn.execute(
        "INSERT INTO embedding_profiles (profile_id, model_name) VALUES (?, ?)",
        ("p1", "test-model"),
    )
    conn.commit()

    repo = ChunkEmbeddingRepository(conn)
    embedding = {
        "chunk_id": "c1",
        "profile_id": "p1",
        "vector_rowid": "old",
        "content_hash": "abc",
        "embedding_text_hash": "def",
        "embedded_at": "2025-01-01T00:00:00",
        "status": "ready",
    }
    repo.upsert(embedding)
    embedding["vector_rowid"] = "new"
    repo.upsert(embedding)

    result = repo.get_by_chunk("c1")
    assert result is not None
    assert result["vector_rowid"] == "new"


def test_chunk_embedding_get_by_chunk_not_found(conn) -> None:
    repo = ChunkEmbeddingRepository(conn)
    assert repo.get_by_chunk("nope") is None


def test_chunk_embedding_count(conn) -> None:
    repo = ChunkEmbeddingRepository(conn)
    assert repo.count() == 0


# ── IndexRunRepository tests ─────────────────────────────────────────────────


def test_index_run_create_and_update(conn) -> None:
    repo = IndexRunRepository(conn)
    run = {
        "run_id": "r1",
        "status": "running",
        "files_seen": 0,
        "files_changed": 0,
        "chunks_created": 0,
        "chunks_deleted": 0,
        "embeddings_created": 0,
    }
    repo.create(run)

    result = repo.get("r1")
    assert result is not None
    assert result["status"] == "running"

    repo.update("r1", {
        "status": "done",
        "files_seen": 10,
        "chunks_created": 25,
        "finished_at": "2025-01-01T12:00:00",
    })

    result = repo.get("r1")
    assert result is not None
    assert result["status"] == "done"
    assert result["files_seen"] == 10
    assert result["chunks_created"] == 25


def test_index_run_get_not_found(conn) -> None:
    repo = IndexRunRepository(conn)
    assert repo.get("nope") is None


def test_index_run_update_empty_data(conn) -> None:
    repo = IndexRunRepository(conn)
    repo.create({"run_id": "r1", "status": "running"})
    repo.update("r1", {})  # should not raise

    result = repo.get("r1")
    assert result is not None
    assert result["status"] == "running"


# ── Count methods across all repositories ────────────────────────────────────


def test_count_methods(conn) -> None:
    file_repo = FileRepository(conn)
    section_repo = SectionRepository(conn)
    chunk_repo = ChunkRepository(conn)
    embedding_repo = ChunkEmbeddingRepository(conn)

    assert file_repo.count() == 0
    assert section_repo.count() == 0
    assert chunk_repo.count() == 0
    assert embedding_repo.count() == 0

    file_repo.upsert(_file_dict(file_id="f1"))
    file_repo.upsert(_file_dict(file_id="f2", relative_path="other.md"))
    section_repo.upsert(_section_dict(section_id="s1", file_id="f1"))
    section_repo.upsert(_section_dict(section_id="s2", file_id="f2"))
    chunk_repo.upsert(_chunk_dict(chunk_id="c1", file_id="f1", section_id="s1"))
    chunk_repo.upsert(_chunk_dict(chunk_id="c2", file_id="f2", section_id="s2"))

    conn.execute(
        "INSERT INTO embedding_profiles (profile_id, model_name) VALUES (?, ?)",
        ("p1", "test-model"),
    )
    conn.commit()
    embedding_repo.upsert({
        "chunk_id": "c1",
        "profile_id": "p1",
        "vector_rowid": "v1",
        "content_hash": "a",
        "embedding_text_hash": "b",
        "status": "ready",
    })

    assert file_repo.count() == 2
    assert section_repo.count() == 2
    assert chunk_repo.count() == 2
    assert embedding_repo.count() == 1
