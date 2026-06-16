"""Tests for the scan CLI command."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from typer.testing import CliRunner

from mdrack.cli.app import app

runner = CliRunner()


def test_scan_empty_directory() -> None:
    """Scan an empty directory should return ok with zero counts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = runner.invoke(app, ["scan", "--root", tmpdir, "--fake-embeddings"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["command"] == "scan"
        assert "run_id" in data
        assert data["summary"]["files_seen"] == 0
        assert data["summary"]["files_changed"] == 0


def test_scan_creates_index() -> None:
    """Scan with markdown files should create index entries."""
    with tempfile.TemporaryDirectory() as tmpdir:
        md_file = Path(tmpdir) / "test.md"
        md_file.write_text("# Hello\n\nThis is a test.\n", encoding="utf-8")

        result = runner.invoke(app, ["scan", "--root", tmpdir, "--fake-embeddings"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["summary"]["files_seen"] == 1
        assert data["summary"]["files_changed"] == 1
        assert data["summary"]["chunks_created"] >= 1


def test_scan_json_output() -> None:
    """Scan output should be valid JSON with expected fields."""
    with tempfile.TemporaryDirectory() as tmpdir:
        md_file = Path(tmpdir) / "doc.md"
        md_file.write_text("# Doc\n\nContent here.\n", encoding="utf-8")

        result = runner.invoke(app, ["scan", "--root", tmpdir, "--fake-embeddings"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "ok" in data
        assert "command" in data
        assert "run_id" in data
        assert "summary" in data
        summary = data["summary"]
        assert "files_seen" in summary
        assert "files_changed" in summary
        assert "files_skipped" in summary
        assert "files_failed" in summary
        assert "sections_created" in summary
        assert "chunks_created" in summary
        assert "chunks_deleted" in summary
        assert "embeddings_created" in summary


def test_scan_with_fake_embeddings() -> None:
    """Scan with --fake-embeddings flag should work without LM Studio."""
    with tempfile.TemporaryDirectory() as tmpdir:
        md_file = Path(tmpdir) / "notes.md"
        md_file.write_text("# Notes\n\nSome notes content.\n", encoding="utf-8")

        result = runner.invoke(app, ["scan", "--root", tmpdir, "--fake-embeddings"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["ok"] is True
        assert data["summary"]["embeddings_created"] >= 1


def test_scan_help() -> None:
    """Scan command should have a help message."""
    result = runner.invoke(app, ["scan", "--help"])
    assert result.exit_code == 0
    assert "Scan and index Markdown files" in result.output
    assert "--root" in result.output
    assert "--changed" in result.output
    assert "--fake-embeddings" in result.output
