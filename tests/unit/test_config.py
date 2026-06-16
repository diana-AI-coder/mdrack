"""Tests for config/settings loader."""

from __future__ import annotations

from pathlib import Path

from mdrack.config.settings import load_settings


def test_defaults_without_config_file(tmp_path: Path) -> None:
    settings = load_settings(root=tmp_path)
    assert settings.root == tmp_path
    assert settings.markdown.encoding == "utf-8"
    assert settings.embedding.model == "qwen3-embedding-0.6b"
    assert settings.search.default_mode == "hybrid"


def test_config_file_overrides_defaults(tmp_path: Path) -> None:
    config_dir = tmp_path / ".mdrack"
    config_dir.mkdir()
    config_file = config_dir / "config.toml"
    config_file.write_text(
        """
[markdown]
encoding = "latin-1"

[embedding]
model = "custom-model"
dimensions = 512
""",
        encoding="utf-8",
    )

    settings = load_settings(root=tmp_path)
    assert settings.markdown.encoding == "latin-1"
    assert settings.embedding.model == "custom-model"
    assert settings.embedding.dimensions == 512


def test_cli_db_path_override(tmp_path: Path) -> None:
    settings = load_settings(root=tmp_path, db_path="/custom/path/db.sqlite")
    assert settings.db_path == Path("/custom/path/db.sqlite").resolve()


def test_index_dir_is_mdrack(tmp_path: Path) -> None:
    settings = load_settings(root=tmp_path)
    assert settings.index_dir == tmp_path / ".mdrack"


def test_frozen_dataclasses(tmp_path: Path) -> None:
    settings = load_settings(root=tmp_path)
    try:
        settings.markdown.encoding = "nope"  # type: ignore[misc]
        raise AssertionError("Should be frozen")
    except AttributeError:
        pass
