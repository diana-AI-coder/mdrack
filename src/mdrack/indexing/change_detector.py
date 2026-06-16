"""Change detector — compare scan candidates against the database."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mdrack.indexing.scanner import FileCandidate
from mdrack.storage.sqlite.repositories import FileRepository


@dataclass
class ChangePlan:
    """Result of comparing filesystem candidates against the database."""

    new_files: list[FileCandidate] = field(default_factory=list)
    changed_files: list[tuple[FileCandidate, dict[str, Any]]] = field(default_factory=list)
    unchanged_files: list[FileCandidate] = field(default_factory=list)
    deleted_files: list[dict[str, Any]] = field(default_factory=list)


class ChangeDetector:
    """Compare scan candidates against stored file records."""

    def __init__(self, file_repo: FileRepository) -> None:
        self._file_repo = file_repo

    def detect(self, candidates: list[FileCandidate]) -> ChangePlan:
        """Compare *candidates* against the DB to produce a change plan."""
        plan = ChangePlan()

        # Index DB records by relative_path for fast lookup
        all_db_files = self._file_repo.list_all(offset=0, limit=100_000)
        db_by_path: dict[str, dict[str, Any]] = {
            f["relative_path"]: f for f in all_db_files
        }

        candidate_paths: set[str] = set()

        for candidate in candidates:
            candidate_paths.add(candidate.relative_path)
            existing = self._file_repo.get_by_path(candidate.relative_path)

            if existing is None:
                plan.new_files.append(candidate)
            elif existing.get("content_hash") != candidate.content_hash:
                plan.changed_files.append((candidate, existing))
            else:
                plan.unchanged_files.append(candidate)

        # Detect deleted files: present in DB but not in candidates
        for rel_path, db_record in db_by_path.items():
            if rel_path not in candidate_paths:
                plan.deleted_files.append(db_record)

        return plan
