"""Main indexer — orchestrates scan, parse, chunk, embed, and store."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mdrack.config.settings import Settings
from mdrack.extract import extract_text
from mdrack.embeddings.provider import EmbeddingProvider
from mdrack.indexing.change_detector import ChangeDetector
from mdrack.indexing.run_log import RunLogger
from mdrack.indexing.scanner import FileCandidate, MarkdownScanner
from mdrack.markdown.chunk_builder import build_chunks
from mdrack.markdown.embedding_text import build_embedding_text, hash_embedding_text
from mdrack.markdown.ir import FinalChunk
from mdrack.markdown.parser import parse_markdown
from mdrack.markdown.section_builder import build_sections
from mdrack.storage.sqlite.connection import get_connection
from mdrack.storage.sqlite.fts import FTSIndex
from mdrack.storage.sqlite.migrations import run_migrations
from mdrack.storage.sqlite.repositories import (
    ChunkEmbeddingRepository,
    ChunkRepository,
    FileRepository,
    SectionRepository,
)
from mdrack.storage.sqlite.vector import VectorIndex, VectorItem

logger = logging.getLogger(__name__)

_MIGRATIONS_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "mdrack" / "storage" / "sqlite" / "migrations"
)


@dataclass
class ScanResult:
    """Summary of an indexing run."""

    run_id: str
    files_seen: int = 0
    files_changed: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    sections_created: int = 0
    chunks_created: int = 0
    chunks_deleted: int = 0
    embeddings_created: int = 0
    errors: list[str] = field(default_factory=list)


class Indexer:
    """Orchestrate the full indexing pipeline."""

    def __init__(
        self,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self._settings = settings
        self._embedding_provider = embedding_provider

    def scan(self, changed_only: bool = False) -> ScanResult:
        """Run full indexing pipeline."""
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        result = ScanResult(run_id=run_id)

        conn = get_connection(self._settings.db_path)
        try:
            run_migrations(conn, _MIGRATIONS_DIR)

            file_repo = FileRepository(conn)
            section_repo = SectionRepository(conn)
            chunk_repo = ChunkRepository(conn)
            chunk_emb_repo = ChunkEmbeddingRepository(conn)
            fts_index = FTSIndex(conn)
            vec_index = VectorIndex(
                conn, dimensions=self._settings.embedding.dimensions
            )
            vec_index.ensure_table()
            run_logger = RunLogger(conn)
            run_logger.create(run_id)

            scanner = MarkdownScanner(
                root=self._settings.root,
                include=self._settings.markdown.include,
                exclude=self._settings.markdown.exclude,
                encoding=self._settings.markdown.encoding,
            )
            candidates = scanner.scan()
            result.files_seen = len(candidates)

            # Determine which files to process
            new_files: list[FileCandidate] = []
            changed_files: list[tuple[FileCandidate, Any]] = []
            deleted_files: list[dict[str, Any]] = []

            if changed_only:
                detector = ChangeDetector(file_repo)
                plan = detector.detect(candidates)
                new_files = plan.new_files
                changed_files = plan.changed_files
                deleted_files = plan.deleted_files
                result.files_skipped = len(plan.unchanged_files)
            else:
                # Full index: treat all candidates as new/changed
                for candidate in candidates:
                    existing = file_repo.get_by_path(candidate.relative_path)
                    if existing is None:
                        new_files.append(candidate)
                    elif existing.get("content_hash") != candidate.content_hash:
                        changed_files.append((candidate, existing))
                    else:
                        result.files_skipped += 1

            # Create embedding profile for this run
            profile_id = f"prof_{uuid.uuid4().hex[:12]}"
            conn.execute(
                "INSERT INTO embedding_profiles "
                "(profile_id, provider, base_url, model_name, dimensions, "
                "embedding_text_version, query_instruction) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    profile_id,
                    self._settings.embedding.provider,
                    self._settings.embedding.base_url,
                    self._settings.embedding.model,
                    self._settings.embedding.dimensions,
                    self._settings.embedding.embedding_text_version,
                    self._settings.embedding.query_instruction,
                ),
            )
            conn.commit()

            # Process new files
            for candidate in new_files:
                try:
                    self._process_file(
                        conn,
                        candidate.path,
                        candidate.relative_path,
                        candidate.content_hash,
                        candidate.size_bytes,
                        candidate.mtime_ns,
                        file_repo,
                        section_repo,
                        chunk_repo,
                        chunk_emb_repo,
                        fts_index,
                        vec_index,
                        profile_id,
                        result,
                    )
                except Exception as exc:
                    msg = f"Failed to index {candidate.relative_path}: {exc}"
                    logger.warning(msg)
                    result.errors.append(msg)
                    result.files_failed += 1

            # Process changed files
            for candidate, _existing in changed_files:
                try:
                    old_file_id = _existing.get("file_id")
                    if old_file_id:
                        self._delete_file_data(
                            conn,
                            old_file_id,
                            chunk_repo,
                            chunk_emb_repo,
                            fts_index,
                            vec_index,
                            section_repo,
                            result,
                        )

                    self._process_file(
                        conn,
                        candidate.path,
                        candidate.relative_path,
                        candidate.content_hash,
                        candidate.size_bytes,
                        candidate.mtime_ns,
                        file_repo,
                        section_repo,
                        chunk_repo,
                        chunk_emb_repo,
                        fts_index,
                        vec_index,
                        profile_id,
                        result,
                        existing_file_id=old_file_id,
                    )
                except Exception as exc:
                    msg = f"Failed to reindex {candidate.relative_path}: {exc}"
                    logger.warning(msg)
                    result.errors.append(msg)
                    result.files_failed += 1

            # Delete orphaned chunks for deleted files
            for db_file in deleted_files:
                file_id = db_file.get("file_id")
                if file_id:
                    self._delete_file_data(
                        conn,
                        file_id,
                        chunk_repo,
                        chunk_emb_repo,
                        fts_index,
                        vec_index,
                        section_repo,
                        result,
                    )
                    file_repo.mark_deleted(file_id)

            # Log the run
            status = "done" if not result.errors else "completed_with_errors"
            error_msg = "; ".join(result.errors) if result.errors else None
            run_logger.finish(
                run_id,
                status=status,
                files_seen=result.files_seen,
                files_changed=result.files_changed,
                files_skipped=result.files_skipped,
                files_failed=result.files_failed,
                sections_created=result.sections_created,
                chunks_created=result.chunks_created,
                chunks_deleted=result.chunks_deleted,
                embeddings_created=result.embeddings_created,
                error_message=error_msg,
            )
        finally:
            conn.close()

        return result

    def _process_file(
        self,
        conn: sqlite3.Connection,
        path: Path,
        relative_path: str,
        content_hash: str,
        size_bytes: int,
        mtime_ns: int,
        file_repo: FileRepository,
        section_repo: SectionRepository,
        chunk_repo: ChunkRepository,
        chunk_emb_repo: ChunkEmbeddingRepository,
        fts_index: FTSIndex,
        vec_index: VectorIndex,
        profile_id: str,
        result: ScanResult,
        existing_file_id: str | None = None,
    ) -> None:
        """Process a single file through the full pipeline."""
        raw_markdown = extract_text(path, encoding=self._settings.markdown.encoding)

        # Parse
        doc = parse_markdown(relative_path, raw_markdown)

        # Reuse existing file_id if re-indexing, otherwise generate new
        file_id = existing_file_id if existing_file_id else f"file_{uuid.uuid4().hex[:12]}"

        # Build sections
        sections = build_sections(doc, file_id)

        # Store file record
        file_repo.upsert(
            {
                "file_id": file_id,
                "root_path": str(self._settings.root),
                "relative_path": relative_path,
                "filename": path.name,
                "title": doc.title,
                "content_hash": content_hash,
                "size_bytes": size_bytes,
                "mtime_ns": mtime_ns,
                "char_count": len(raw_markdown),
                "token_estimate": len(raw_markdown) // 4,
                "raw_markdown": raw_markdown,
                "frontmatter_json": json.dumps(doc.frontmatter) if doc.frontmatter else None,
                "status": "indexed",
            }
        )

        # Store sections
        for idx, section in enumerate(sections):
            section_repo.upsert(
                {
                    "section_id": section.section_id,
                    "file_id": file_id,
                    "parent_section_id": None,
                    "heading_level": section.heading_level,
                    "heading": section.heading,
                    "heading_path_json": json.dumps(section.heading_path),
                    "start_line": section.start_line,
                    "end_line": section.end_line,
                    "char_count": sum(len(b.text) for b in section.blocks),
                    "token_estimate": sum(len(b.text) for b in section.blocks) // 4,
                    "section_index": idx,
                }
            )
            result.sections_created += 1

        # Build chunks
        local_chunks = build_chunks(doc, sections, file_id)

        if not local_chunks:
            result.files_changed += 1
            return

        # Generate globally unique chunk IDs while preserving linking
        chunk_id_map: dict[str, str] = {}
        for chunk in local_chunks:
            chunk_id_map[chunk.chunk_id] = f"chk_{uuid.uuid4().hex[:12]}"

        # Remap chunk IDs in the chunks
        global_chunks: list[FinalChunk] = []
        for chunk in local_chunks:
            global_id = chunk_id_map[chunk.chunk_id]
            prev_global = (
                chunk_id_map[chunk.previous_chunk_id]
                if chunk.previous_chunk_id and chunk.previous_chunk_id in chunk_id_map
                else None
            )
            next_global = (
                chunk_id_map[chunk.next_chunk_id]
                if chunk.next_chunk_id and chunk.next_chunk_id in chunk_id_map
                else None
            )
            global_chunks.append(
                FinalChunk(
                    chunk_id=global_id,
                    file_id=chunk.file_id,
                    section_id=chunk.section_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    embedding_text=chunk.embedding_text,
                    heading_path=chunk.heading_path,
                    content_type=chunk.content_type,
                    code_language=chunk.code_language,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    char_count=chunk.char_count,
                    token_estimate=chunk.token_estimate,
                    content_hash=chunk.content_hash,
                    embedding_text_hash=hash_embedding_text(
                        build_embedding_text(chunk, doc)
                    ),
                    previous_chunk_id=prev_global,
                    next_chunk_id=next_global,
                    block_ranges_json=chunk.block_ranges_json,
                )
            )

        # Build embedding texts and batch call provider
        embedding_texts = [build_embedding_text(c, doc) for c in global_chunks]
        batch_size = self._settings.embedding.batch_size

        for i in range(0, len(embedding_texts), batch_size):
            batch_texts = embedding_texts[i : i + batch_size]
            batch_chunks = global_chunks[i : i + batch_size]

            vectors = self._embedding_provider.embed_documents(batch_texts)

            # Store chunks, FTS, vectors, and embeddings
            # Disable FK checks temporarily for self-referential chunk links
            conn.execute("PRAGMA foreign_keys=OFF")
            for chunk, vector, _emb_text in zip(batch_chunks, vectors, batch_texts, strict=True):
                chunk_repo.upsert(
                    {
                        "chunk_id": chunk.chunk_id,
                        "file_id": chunk.file_id,
                        "section_id": chunk.section_id,
                        "chunk_index": chunk.chunk_index,
                        "content": chunk.content,
                        "embedding_text": chunk.embedding_text,
                        "heading_path_json": json.dumps(chunk.heading_path),
                        "content_type": chunk.content_type,
                        "code_language": chunk.code_language,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "char_count": chunk.char_count,
                        "token_estimate": chunk.token_estimate,
                        "content_hash": chunk.content_hash,
                        "embedding_text_hash": chunk.embedding_text_hash,
                        "previous_chunk_id": chunk.previous_chunk_id,
                        "next_chunk_id": chunk.next_chunk_id,
                        "block_ranges_json": chunk.block_ranges_json,
                    }
                )

                # FTS
                heading_path_str = (
                    " > ".join(chunk.heading_path) if chunk.heading_path else ""
                )
                fts_index.upsert_chunks(
                    [
                        {
                            "chunk_id": chunk.chunk_id,
                            "file_id": chunk.file_id,
                            "section_id": chunk.section_id or "",
                            "title": doc.title,
                            "heading_path": heading_path_str,
                            "content": chunk.content,
                        }
                    ]
                )

                # Vector
                vec_index.upsert(
                    [VectorItem(chunk_id=chunk.chunk_id, vector=vector)]
                )

                # Embedding record
                chunk_emb_repo.upsert(
                    {
                        "chunk_id": chunk.chunk_id,
                        "profile_id": profile_id,
                        "vector_rowid": chunk.chunk_id,
                        "content_hash": chunk.content_hash,
                        "embedding_text_hash": chunk.embedding_text_hash,
                        "status": "ready",
                    }
                )
                result.embeddings_created += 1

            conn.execute("PRAGMA foreign_keys=ON")

        result.chunks_created += len(global_chunks)
        result.files_changed += 1

    def _delete_file_data(
        self,
        conn: sqlite3.Connection,
        file_id: str,
        chunk_repo: ChunkRepository,
        chunk_emb_repo: ChunkEmbeddingRepository,
        fts_index: FTSIndex,
        vec_index: VectorIndex,
        section_repo: SectionRepository,
        result: ScanResult | None = None,
    ) -> None:
        """Delete all data associated with a file."""
        # Collect chunk IDs before deleting
        chunks = chunk_repo.list_by_file(file_id)
        chunk_ids = [c["chunk_id"] for c in chunks]

        # Delete vectors
        vec_index.delete(chunk_ids)

        # Delete FTS
        fts_index.delete_by_file(file_id)

        # Delete chunk embeddings first (FK to chunks)
        for cid in chunk_ids:
            conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ?", (cid,))

        # Delete chunks
        chunk_repo.delete_by_file(file_id)

        # Delete sections
        sections = section_repo.list_by_file(file_id)
        for section in sections:
            conn.execute(
                "DELETE FROM sections WHERE section_id = ?", (section["section_id"],)
            )
        conn.commit()

        if result is not None:
            result.chunks_deleted += len(chunk_ids)
            result.files_changed += 0

    def rebuild_embeddings(self) -> int:
        """Re-generate embeddings for all existing chunks."""
        conn = get_connection(self._settings.db_path)
        chunk_emb_repo = ChunkEmbeddingRepository(conn)
        vec_index = VectorIndex(conn, dimensions=self._settings.embedding.dimensions)
        # We need the profile for the current settings to use it in re-embedding
        # Find active profile or use latest
        profile = conn.execute(
            "SELECT profile_id FROM embedding_profiles ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        if not profile:
            raise ValueError("No embedding profile found.")
        profile_id = profile[0]

        chunks = conn.execute("SELECT * FROM chunks").fetchall()
        count = 0
        batch_size = self._settings.embedding.batch_size
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            batch_texts = [c["embedding_text"] for c in batch]
            vectors = self._embedding_provider.embed_documents(batch_texts)
            for chunk, vector in zip(batch, vectors, strict=True):
                vec_index.upsert([VectorItem(chunk_id=chunk["chunk_id"], vector=vector)])
                chunk_emb_repo.upsert(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "profile_id": profile_id,
                        "vector_rowid": chunk["chunk_id"],
                        "content_hash": chunk["content_hash"],
                        "embedding_text_hash": chunk["embedding_text_hash"],
                        "status": "ready",
                    }
                )
                count += 1
        conn.close()
        return count
