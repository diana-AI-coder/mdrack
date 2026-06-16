"""Tests for CLI help output."""

from typer.testing import CliRunner

from mdrack.cli.app import app

runner = CliRunner()


def test_help_exits_zero() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0


def test_help_contains_usage() -> None:
    result = runner.invoke(app, ["--help"])
    assert "mdrack" in result.output.lower()


def test_version_exists() -> None:
    from mdrack import __version__

    assert __version__ == "0.1.0"
