"""Discover MDRack store by walking up directories."""

from __future__ import annotations

from pathlib import Path


def find_store_root(start: Path | None = None) -> Path | None:
    """Walk up from *start* looking for .mdrack/config.toml.

    Returns the directory containing .mdrack/ or None if not found.
    """
    current = (start or Path.cwd()).resolve()

    for _ in range(100):  # safety limit
        candidate = current / ".mdrack" / "config.toml"
        if candidate.exists():
            return current
        parent = current.parent
        if parent == current:
            break
        current = parent

    return None
