"""Tests for mdrack.indexing.change_detector."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mdrack.indexing.change_detector import ChangeDetector
from mdrack.indexing.scanner import FileCandidate
from mdrack.storage.sqlite.repositories import FileRepository


def _make_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE files (
            file_id TEXT PRIMARY KEY,
            relative_path TEXT NOT NULL,
            content_hash TEXT,
            size_bytes INTEGER,
            status TEXT DEFAULT 'active'
        );
        """
    )
    return conn


def _candidate(path: Path, rel: str, content_hash: str) -> FileCandidate:
    return FileCandidate(
        path=path,
        relative_path=rel,
        content_hash=content_hash,
        size_bytes=100,
        mtime_ns=0,
    )


def _insert_file(conn: sqlite3.Connection, rel: str, content_hash: str) -> None:
    conn.execute(
        "INSERT INTO files (file_id, relative_path, content_hash, size_bytes) "
        "VALUES (?, ?, ?, ?)",
        (f"fid-{rel}", rel, content_hash, 100),
    )
    conn.commit()


def test_detect_new_files(tmp_path: Path) -> None:
    conn = _make_conn()
    repo = FileRepository(conn)

    c = _candidate(tmp_path / "new.md", "new.md", "aaa")
    plan = ChangeDetector(repo).detect([c])

    assert len(plan.new_files) == 1
    assert plan.new_files[0].relative_path == "new.md"
    assert plan.changed_files == []
    assert plan.unchanged_files == []
    assert plan.deleted_files == []


def test_detect_changed_files(tmp_path: Path) -> None:
    conn = _make_conn()
    repo = FileRepository(conn)
    _insert_file(conn, "doc.md", "old_hash")

    c = _candidate(tmp_path / "doc.md", "doc.md", "new_hash")
    plan = ChangeDetector(repo).detect([c])

    assert len(plan.changed_files) == 1
    assert plan.changed_files[0][0].relative_path == "doc.md"
    assert plan.new_files == []
    assert plan.unchanged_files == []
    assert plan.deleted_files == []


def test_detect_unchanged_files(tmp_path: Path) -> None:
    conn = _make_conn()
    repo = FileRepository(conn)
    _insert_file(conn, "doc.md", "same_hash")

    c = _candidate(tmp_path / "doc.md", "doc.md", "same_hash")
    plan = ChangeDetector(repo).detect([c])

    assert len(plan.unchanged_files) == 1
    assert plan.new_files == []
    assert plan.changed_files == []
    assert plan.deleted_files == []


def test_detect_deleted_files(tmp_path: Path) -> None:
    conn = _make_conn()
    repo = FileRepository(conn)
    _insert_file(conn, "old.md", "abc")

    plan = ChangeDetector(repo).detect([])

    assert len(plan.deleted_files) == 1
    assert plan.deleted_files[0]["relative_path"] == "old.md"
    assert plan.new_files == []
    assert plan.changed_files == []
    assert plan.unchanged_files == []


def test_detect_mixed_changes(tmp_path: Path) -> None:
    conn = _make_conn()
    repo = FileRepository(conn)
    _insert_file(conn, "changed.md", "old_hash")
    _insert_file(conn, "unchanged.md", "same_hash")
    _insert_file(conn, "deleted.md", "def")

    c_changed = _candidate(tmp_path / "changed.md", "changed.md", "new_hash")
    c_unchanged = _candidate(tmp_path / "unchanged.md", "unchanged.md", "same_hash")
    c_new = _candidate(tmp_path / "brand_new.md", "brand_new.md", "xyz")

    plan = ChangeDetector(repo).detect([c_changed, c_unchanged, c_new])

    assert len(plan.new_files) == 1
    assert plan.new_files[0].relative_path == "brand_new.md"
    assert len(plan.changed_files) == 1
    assert plan.changed_files[0][0].relative_path == "changed.md"
    assert len(plan.unchanged_files) == 1
    assert plan.unchanged_files[0].relative_path == "unchanged.md"
    assert len(plan.deleted_files) == 1
    assert plan.deleted_files[0]["relative_path"] == "deleted.md"
