"""Markdown file scanner — discovers files matching include/exclude patterns."""

from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileCandidate:
    """A discovered Markdown file with metadata for indexing."""

    path: Path
    relative_path: str
    content_hash: str
    size_bytes: int
    mtime_ns: int


_DEFAULT_INCLUDE: list[str] = ["**/*.md"]
_DEFAULT_EXCLUDE: list[str] = [".git/**", ".mdrack/**", ".venv/**", "node_modules/**"]


def _is_excluded(relative: str, patterns: list[str]) -> bool:
    """Return True if *relative* matches any exclude pattern."""
    return any(fnmatch.fnmatch(relative, pat) for pat in patterns)


class MarkdownScanner:
    """Walk a root directory and return Markdown file candidates."""

    def __init__(
        self,
        root: Path,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        encoding: str = "utf-8",
    ) -> None:
        self._root = root.resolve()
        self._include = include if include is not None else list(_DEFAULT_INCLUDE)
        self._exclude = exclude if exclude is not None else list(_DEFAULT_EXCLUDE)
        self._encoding = encoding

    # ------------------------------------------------------------------
    def _collect_paths(self) -> list[Path]:
        """Walk the root and collect paths matching include patterns."""
        matched: list[Path] = []
        for pat in self._include:
            for p in self._root.glob(pat):
                if p.is_file():
                    matched.append(p)
        # deduplicate while preserving order
        seen: set[Path] = set()
        unique: list[Path] = []
        for p in matched:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return unique

    # ------------------------------------------------------------------
    def scan(self) -> list[FileCandidate]:
        """Find all Markdown files matching include/exclude patterns."""
        candidates: list[FileCandidate] = []

        for path in self._collect_paths():
            try:
                rel = path.relative_to(self._root).as_posix()
            except ValueError:
                continue

            if _is_excluded(rel, self._exclude):
                continue

            try:
                content_bytes = path.read_bytes()
            except OSError:
                continue

            stat = path.stat()
            content_hash = hashlib.sha256(content_bytes).hexdigest()

            candidates.append(
                FileCandidate(
                    path=path,
                    relative_path=rel,
                    content_hash=content_hash,
                    size_bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                )
            )

        return candidates
