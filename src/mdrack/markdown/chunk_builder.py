"""Splits sections into meaningful chunks for indexing and embedding."""

from __future__ import annotations

import hashlib
from typing import Literal

from mdrack.markdown.ir import FinalChunk, MarkdownBlock, ParsedDocument, SectionNode

SOFT_MIN_CHARS = 900
TARGET_CHARS = 3200
SOFT_MAX_CHARS = 5000
HARD_MAX_CHARS = 8000
OVERLAP_CHARS = 250

ChunkDataType = Literal["text", "code", "mermaid", "table", "mixed", "quote"]


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_tokens(text: str) -> int:
    return len(text) // 4


def _block_char_count(block: MarkdownBlock) -> int:
    return len(block.text)


def _detect_content_type(
    blocks: list[MarkdownBlock],
) -> ChunkDataType:
    if not blocks:
        return "text"
    kinds = {b.kind for b in blocks}
    if kinds <= {"paragraph", "list", "unknown"}:
        return "text"
    if kinds == {"code"}:
        return "code"
    if kinds == {"mermaid"}:
        return "mermaid"
    if kinds == {"table"}:
        return "table"
    if kinds == {"quote"}:
        return "quote"
    return "mixed"


def _is_atomic(block: MarkdownBlock) -> bool:
    return block.kind in ("code", "mermaid", "table")


def _blocks_total_chars(blocks: list[MarkdownBlock]) -> int:
    return sum(_block_char_count(b) for b in blocks)


def _compose_content(blocks: list[MarkdownBlock], prefix: str = "") -> str:
    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    for b in blocks:
        parts.append(b.text)
    return "\n\n".join(parts)


def _make_chunk_data(
    blocks: list[MarkdownBlock],
    heading_path: list[str],
    content_prefix: str = "",
) -> tuple[str, str, ChunkDataType, str | None, int, int]:
    """Return (content, embedding_text, content_type, code_language, start_line, end_line)."""
    content = _compose_content(blocks, content_prefix)

    heading_prefix = ""
    if heading_path:
        heading_prefix = " > ".join(heading_path) + "\n\n"
    embedding_text = heading_prefix + content

    content_type = _detect_content_type(blocks)
    code_language: str | None = None
    if blocks and blocks[0].kind == "code":
        code_language = blocks[0].code_language

    start_line = blocks[0].start_line
    end_line = blocks[-1].end_line
    return content, embedding_text, content_type, code_language, start_line, end_line


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Split a long text string into pieces of at most max_chars."""
    if len(text) <= max_chars:
        return [text]
    result: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            result.append(remaining)
            break
        cut = remaining.rfind("\n", 0, max_chars)
        if cut == 0 or cut < max_chars // 2:
            cut = max_chars
        result.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    return result


def _split_section_blocks(
    blocks: list[MarkdownBlock],
) -> list[list[MarkdownBlock]]:
    """Split a section's blocks into sub-groups for chunking.

    Atomic blocks (code/mermaid/table) stay whole unless they exceed hard_max_chars.
    Text blocks are grouped, targeting target_chars per group.
    """
    if not blocks:
        return []

    groups: list[list[MarkdownBlock]] = []
    current_text_group: list[MarkdownBlock] = []
    current_text_chars = 0

    for block in blocks:
        if _is_atomic(block):
            if current_text_group:
                groups.append(current_text_group)
                current_text_group = []
                current_text_chars = 0

            block_chars = _block_char_count(block)
            if block_chars > HARD_MAX_CHARS:
                chunks_text = _split_long_text(block.text, HARD_MAX_CHARS)
                for ct in chunks_text:
                    groups.append([
                        MarkdownBlock(
                            block_id=block.block_id,
                            kind=block.kind,
                            text=ct,
                            start_line=block.start_line,
                            end_line=block.end_line,
                            heading_level=block.heading_level,
                            code_language=block.code_language,
                        )
                    ])
            else:
                groups.append([block])
        else:
            block_chars = _block_char_count(block)
            if current_text_chars + block_chars > SOFT_MAX_CHARS and current_text_group:
                groups.append(current_text_group)
                current_text_group = []
                current_text_chars = 0
            current_text_group.append(block)
            current_text_chars += block_chars

    if current_text_group:
        groups.append(current_text_group)

    return groups


def _split_text_blocks(
    blocks: list[MarkdownBlock],
    target_chars: int,
) -> list[list[MarkdownBlock]]:
    """Split a group of text blocks into sub-groups targeting target_chars."""
    total = _blocks_total_chars(blocks)
    if total <= target_chars:
        return [blocks]

    groups: list[list[MarkdownBlock]] = []
    current: list[MarkdownBlock] = []
    current_chars = 0

    for block in blocks:
        block_chars = _block_char_count(block)
        if current_chars + block_chars > target_chars and current:
            groups.append(current)
            current = []
            current_chars = 0
        current.append(block)
        current_chars += block_chars

    if current:
        groups.append(current)

    return groups


class _ChunkSpec:
    """Intermediate representation of a chunk before final assembly."""

    __slots__ = (
        "blocks",
        "heading_path",
        "content_prefix",
        "section_id",
    )

    def __init__(
        self,
        blocks: list[MarkdownBlock],
        heading_path: list[str],
        section_id: str | None,
        content_prefix: str = "",
    ) -> None:
        self.blocks = blocks
        self.heading_path = heading_path
        self.section_id = section_id
        self.content_prefix = content_prefix


def _section_to_specs(section: SectionNode) -> list[_ChunkSpec]:
    """Convert a section into a list of ChunkSpec objects (splitting large sections)."""
    blocks = section.blocks
    if not blocks:
        return []

    total_chars = _blocks_total_chars(blocks)

    if total_chars <= SOFT_MAX_CHARS:
        return [_ChunkSpec(blocks, section.heading_path, section.section_id)]

    sub_groups = _split_section_blocks(blocks)

    specs: list[_ChunkSpec] = []
    pending_text: list[list[MarkdownBlock]] = []

    for group in sub_groups:
        if len(group) == 1 and _is_atomic(group[0]):
            if pending_text:
                for sub in _split_text_blocks(
                    [b for grp in pending_text for b in grp], TARGET_CHARS
                ):
                    specs.append(_ChunkSpec(sub, section.heading_path, section.section_id))
                pending_text = []
            specs.append(_ChunkSpec(group, section.heading_path, section.section_id))
        else:
            pending_text.append(group)

    if pending_text:
        merged: list[MarkdownBlock] = [b for grp in pending_text for b in grp]
        for sub in _split_text_blocks(merged, TARGET_CHARS):
            specs.append(_ChunkSpec(sub, section.heading_path, section.section_id))

    return specs


def build_chunks(
    doc: ParsedDocument,
    sections: list[SectionNode],
    file_id: str,
) -> list[FinalChunk]:
    """Build chunks from sections."""
    all_specs: list[_ChunkSpec] = []
    for section in sections:
        all_specs.extend(_section_to_specs(section))

    raw_chunks: list[FinalChunk] = []
    previous_tail = ""

    for spec in all_specs:
        is_text_only = all(not _is_atomic(b) for b in spec.blocks)

        prefix = ""
        if is_text_only and previous_tail:
            prefix = previous_tail

        content, embedding_text, content_type, code_language, start_line, end_line = (
            _make_chunk_data(spec.blocks, spec.heading_path, prefix)
        )

        chunk = FinalChunk(
            chunk_id="",
            file_id=file_id,
            section_id=spec.section_id,
            chunk_index=0,
            content=content,
            embedding_text=embedding_text,
            heading_path=list(spec.heading_path),
            content_type=content_type,
            code_language=code_language,
            start_line=start_line,
            end_line=end_line,
            char_count=len(content),
            token_estimate=_estimate_tokens(content),
            content_hash=_content_hash(content),
            embedding_text_hash="",
        )
        raw_chunks.append(chunk)

        if is_text_only:
            group_text = "\n\n".join(b.text for b in spec.blocks)
            if len(group_text) > OVERLAP_CHARS:
                previous_tail = group_text[-OVERLAP_CHARS:]
            else:
                previous_tail = group_text
        else:
            previous_tail = ""

    result: list[FinalChunk] = []
    for i, chunk in enumerate(raw_chunks):
        result.append(
            FinalChunk(
                chunk_id=f"chk_{i + 1:03d}",
                file_id=chunk.file_id,
                section_id=chunk.section_id,
                chunk_index=i,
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
                embedding_text_hash=chunk.embedding_text_hash,
                previous_chunk_id=f"chk_{i:03d}" if i > 0 else None,
                next_chunk_id=f"chk_{i + 2:03d}" if i < len(raw_chunks) - 1 else None,
            )
        )

    return result
