"""Tests for SQLite connection and migrations."""

from __future__ import annotations

from pathlib import Path

from mdrack.storage.sqlite.connection import get_connection
from mdrack.storage.sqlite.migrations import run_migrations


def test_connection_wal_mode(tmp_path: Path) -> None:
    """Connection uses WAL journal mode."""
    db = tmp_path / "test.db"
    conn = get_connection(db)
    result = conn.execute("PRAGMA journal_mode").fetchone()
    assert result[0] == "wal"
    conn.close()


def test_connection_foreign_keys(tmp_path: Path) -> None:
    """Connection has foreign keys enabled."""
    db = tmp_path / "test.db"
    conn = get_connection(db)
    result = conn.execute("PRAGMA foreign_keys").fetchone()
    assert result[0] == 1
    conn.close()


def test_migrations_create_schema_table(tmp_path: Path) -> None:
    """Migrations create schema_migrations table."""
    db = tmp_path / "test.db"
    conn = get_connection(db)
    migrations_dir = Path("src/mdrack/storage/sqlite/migrations")
    run_migrations(conn, migrations_dir)
    tables = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    ]
    assert "schema_migrations" in tables
    conn.close()


def test_migrations_create_all_tables(tmp_path: Path) -> None:
    """Migrations create all required tables."""
    db = tmp_path / "test.db"
    conn = get_connection(db)
    migrations_dir = Path("src/mdrack/storage/sqlite/migrations")
    run_migrations(conn, migrations_dir)
    tables = [
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    ]
    for expected in [
        "files",
        "sections",
        "chunks",
        "embedding_profiles",
        "chunk_embeddings",
        "index_runs",
        "diagnostics",
    ]:
        assert expected in tables, f"Missing table: {expected}"
    conn.close()


def test_migrations_idempotent(tmp_path: Path) -> None:
    """Running migrations twice does not fail."""
    db = tmp_path / "test.db"
    conn = get_connection(db)
    migrations_dir = Path("src/mdrack/storage/sqlite/migrations")
    run_migrations(conn, migrations_dir)
    run_migrations(conn, migrations_dir)  # should not raise
    conn.close()


def test_migrations_record_versions(tmp_path: Path) -> None:
    """Migrations record applied versions."""
    db = tmp_path / "test.db"
    conn = get_connection(db)
    migrations_dir = Path("src/mdrack/storage/sqlite/migrations")
    run_migrations(conn, migrations_dir)
    versions = [
        r[0]
        for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
    ]
    assert "0001" in versions
    assert "0002" in versions
    conn.close()
