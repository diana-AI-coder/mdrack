"""Build contextual embedding text and hash it for staleness checks."""

from __future__ import annotations

import hashlib

from mdrack.markdown.ir import FinalChunk, ParsedDocument

EMBEDDING_TEXT_VERSION = 1


def _format_heading_path(heading_path: list[str]) -> str:
    """Format heading path as ' > '-separated string."""
    if not heading_path:
        return "[]"
    return " > ".join(heading_path)


def build_embedding_text(
    chunk: FinalChunk,
    doc: ParsedDocument,
) -> str:
    """Build the embedding text for a chunk with document context."""
    heading_path_str = _format_heading_path(chunk.heading_path)
    return (
        f"Document title: {doc.title}\n"
        f"Path: {doc.path}\n"
        f"Heading path: {heading_path_str}\n"
        f"Content type: {chunk.content_type}\n"
        f"\n"
        f"{chunk.content}"
    )


def hash_embedding_text(text: str) -> str:
    """Return SHA-256 hex digest of embedding text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
