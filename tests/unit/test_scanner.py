"""Tests for mdrack.indexing.scanner."""

from __future__ import annotations

import hashlib
from pathlib import Path

from mdrack.indexing.scanner import MarkdownScanner


def _write(path: Path, content: str = "# Hello\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_scan_finds_markdown_files(tmp_path: Path) -> None:
    _write(tmp_path / "a.md")
    _write(tmp_path / "b.md")

    scanner = MarkdownScanner(tmp_path)
    candidates = scanner.scan()

    names = sorted(c.relative_path for c in candidates)
    assert names == ["a.md", "b.md"]


def test_scan_respects_include_patterns(tmp_path: Path) -> None:
    _write(tmp_path / "docs" / "guide.md")
    _write(tmp_path / "src" / "main.py", "# not markdown")

    scanner = MarkdownScanner(tmp_path, include=["docs/**/*.md"])
    candidates = scanner.scan()

    assert len(candidates) == 1
    assert candidates[0].relative_path == "docs/guide.md"


def test_scan_respects_exclude_patterns(tmp_path: Path) -> None:
    _write(tmp_path / "README.md")
    _write(tmp_path / ".venv" / "lib" / "pkg.md")
    _write(tmp_path / "node_modules" / "dep.md")

    scanner = MarkdownScanner(tmp_path)
    candidates = scanner.scan()

    rels = [c.relative_path for c in candidates]
    assert rels == ["README.md"]


def test_scan_computes_content_hash(tmp_path: Path) -> None:
    content = "# Title\n\nBody text."
    _write(tmp_path / "doc.md", content)

    scanner = MarkdownScanner(tmp_path)
    candidates = scanner.scan()

    assert len(candidates) == 1
    expected = hashlib.sha256((tmp_path / "doc.md").read_bytes()).hexdigest()
    assert candidates[0].content_hash == expected


def test_scan_empty_directory(tmp_path: Path) -> None:
    scanner = MarkdownScanner(tmp_path)
    candidates = scanner.scan()
    assert candidates == []


def test_scan_skips_non_markdown(tmp_path: Path) -> None:
    _write(tmp_path / "main.py", "# python comment")
    _write(tmp_path / "data.json", '{"key": "value"}')
    _write(tmp_path / "notes.md", "# notes")

    scanner = MarkdownScanner(tmp_path)
    candidates = scanner.scan()

    assert len(candidates) == 1
    assert candidates[0].relative_path == "notes.md"
