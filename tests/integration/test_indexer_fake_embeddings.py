"""Integration tests for the Indexer with FakeEmbeddingProvider."""

from __future__ import annotations

from pathlib import Path

from mdrack.config.settings import ChunkingSettings, EmbeddingSettings, MarkdownSettings, Settings
from mdrack.embeddings.fake import FakeEmbeddingProvider
from mdrack.indexing.indexer import Indexer
from mdrack.storage.sqlite.connection import get_connection
from mdrack.storage.sqlite.fts import FTSIndex
from mdrack.storage.sqlite.migrations import run_migrations
from mdrack.storage.sqlite.repositories import (
    ChunkEmbeddingRepository,
    ChunkRepository,
    FileRepository,
)
from mdrack.storage.sqlite.vector import VectorIndex

MIGRATIONS_DIR = Path("src/mdrack/storage/sqlite/migrations")


def _make_settings(root: Path, db_path: Path) -> Settings:
    """Create Settings pointing to a temp directory."""
    return Settings(
        root=root,
        index_dir=root / ".mdrack",
        config_path=root / ".mdrack" / "config.toml",
        db_path=db_path,
        markdown=MarkdownSettings(),
        chunking=ChunkingSettings(),
        embedding=EmbeddingSettings(batch_size=8, dimensions=64),
    )


def test_scan_empty_directory(tmp_path: Path) -> None:
    """Scanning an empty directory should produce zero results."""
    settings = _make_settings(tmp_path, tmp_path / "index.sqlite")
    provider = FakeEmbeddingProvider(dimensions=64)
    indexer = Indexer(settings, provider)

    result = indexer.scan()

    assert result.files_seen == 0
    assert result.files_changed == 0
    assert result.chunks_created == 0
    assert result.errors == []


def test_scan_creates_files_and_chunks(tmp_path: Path) -> None:
    """Scanning a directory with markdown files should create file and chunk records."""
    (tmp_path / "doc.md").write_text("# Hello\n\nSome content here.\n", encoding="utf-8")

    db_path = tmp_path / "index.sqlite"
    settings = _make_settings(tmp_path, db_path)
    provider = FakeEmbeddingProvider(dimensions=64)
    indexer = Indexer(settings, provider)

    result = indexer.scan()

    assert result.files_seen == 1
    assert result.files_changed == 1
    assert result.chunks_created >= 1

    conn = get_connection(db_path)
    file_repo = FileRepository(conn)
    assert file_repo.count() == 1

    chunk_repo = ChunkRepository(conn)
    assert chunk_repo.count() >= 1
    conn.close()


def test_scan_idempotent(tmp_path: Path) -> None:
    """Scanning the same content twice should not create duplicate records."""
    (tmp_path / "doc.md").write_text("# Hello\n\nSome content here.\n", encoding="utf-8")

    db_path = tmp_path / "index.sqlite"
    settings = _make_settings(tmp_path, db_path)
    provider = FakeEmbeddingProvider(dimensions=64)
    indexer = Indexer(settings, provider)

    indexer.scan()
    result2 = indexer.scan()

    conn = get_connection(db_path)
    file_repo = FileRepository(conn)
    assert file_repo.count() == 1
    conn.close()

    # Second run should skip unchanged files
    assert result2.files_skipped >= 1
    assert result2.files_changed == 0


def test_scan_changed_only(tmp_path: Path) -> None:
    """changed_only=True should only process new or modified files."""
    (tmp_path / "doc.md").write_text("# Hello\n\nSome content here.\n", encoding="utf-8")

    db_path = tmp_path / "index.sqlite"
    settings = _make_settings(tmp_path, db_path)
    provider = FakeEmbeddingProvider(dimensions=64)
    indexer = Indexer(settings, provider)

    # Full index
    indexer.scan()

    # Scan with changed_only — nothing changed
    result = indexer.scan(changed_only=True)

    assert result.files_seen == 1
    assert result.files_changed == 0
    assert result.files_skipped == 1

    # Modify the file
    (tmp_path / "doc.md").write_text("# Updated\n\nNew content.\n", encoding="utf-8")

    result = indexer.scan(changed_only=True)

    assert result.files_seen == 1
    assert result.files_changed == 1


def test_scan_handles_parse_error(tmp_path: Path) -> None:
    """Files that cause parse errors should be counted as failed, not crash the run."""
    (tmp_path / "good.md").write_text("# Good\n\nContent.\n", encoding="utf-8")
    (tmp_path / "bad.md").write_bytes(b"\x80\x81\x82")  # invalid UTF-8

    db_path = tmp_path / "index.sqlite"
    settings = _make_settings(tmp_path, db_path)
    provider = FakeEmbeddingProvider(dimensions=64)
    indexer = Indexer(settings, provider)

    result = indexer.scan()

    # good.md should be indexed
    conn = get_connection(db_path)
    file_repo = FileRepository(conn)
    assert file_repo.count() == 1
    conn.close()

    # bad.md should be counted as failed or skipped
    assert result.files_seen == 2
    assert len(result.errors) > 0 or result.files_failed >= 1


def test_scan_creates_fts_rows(tmp_path: Path) -> None:
    """Scanning should populate the FTS index for text search."""
    (tmp_path / "doc.md").write_text(
        "# Guide\n\nSome searchable content about testing.\n", encoding="utf-8"
    )

    db_path = tmp_path / "index.sqlite"
    settings = _make_settings(tmp_path, db_path)
    provider = FakeEmbeddingProvider(dimensions=64)
    indexer = Indexer(settings, provider)

    indexer.scan()

    conn = get_connection(db_path)
    run_migrations(conn, MIGRATIONS_DIR)
    fts = FTSIndex(conn)
    assert fts.count() >= 1

    # Verify search works
    hits = fts.search("testing")
    assert len(hits) >= 1
    conn.close()


def test_scan_creates_vectors(tmp_path: Path) -> None:
    """Scanning should store embedding vectors."""
    (tmp_path / "doc.md").write_text(
        "# Guide\n\nSome content for vector storage.\n", encoding="utf-8"
    )

    db_path = tmp_path / "index.sqlite"
    settings = _make_settings(tmp_path, db_path)
    provider = FakeEmbeddingProvider(dimensions=64)
    indexer = Indexer(settings, provider)

    indexer.scan()

    conn = get_connection(db_path)
    run_migrations(conn, MIGRATIONS_DIR)

    vec = VectorIndex(conn, dimensions=64)
    vec.ensure_table()
    assert vec.count() >= 1

    # Verify embedding records exist
    emb_repo = ChunkEmbeddingRepository(conn)
    assert emb_repo.count() >= 1
    conn.close()
