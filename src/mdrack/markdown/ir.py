"""Internal Markdown document representation (Document IR)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class MarkdownBlock:
    """A single parsed Markdown block."""

    block_id: str
    kind: Literal[
        "heading", "paragraph", "list", "table", "code", "mermaid", "quote", "html", "unknown"
    ]
    text: str
    start_line: int
    end_line: int
    heading_level: int | None = None
    code_language: str | None = None


@dataclass(frozen=True)
class SectionNode:
    """A section defined by a heading in the document tree."""

    section_id: str
    heading: str
    heading_level: int
    heading_path: list[str]
    start_line: int
    end_line: int
    blocks: list[MarkdownBlock] = field(default_factory=list)
    children: list[SectionNode] = field(default_factory=list)


@dataclass(frozen=True)
class ParsedDocument:
    """Complete parse result of a Markdown file."""

    path: str
    title: str
    raw_markdown: str
    frontmatter: dict[str, Any]
    blocks: list[MarkdownBlock]
    line_count: int
    content_hash: str


@dataclass(frozen=True)
class FinalChunk:
    """A chunk ready for indexing and embedding."""

    chunk_id: str
    file_id: str
    section_id: str | None
    chunk_index: int
    content: str
    embedding_text: str
    heading_path: list[str]
    content_type: Literal["text", "code", "mermaid", "table", "mixed", "quote"]
    code_language: str | None
    start_line: int
    end_line: int
    char_count: int
    token_estimate: int | None
    content_hash: str
    embedding_text_hash: str
    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None
    block_ranges_json: str | None = None
