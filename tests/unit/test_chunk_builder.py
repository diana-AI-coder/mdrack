"""Tests for chunk builder."""

from __future__ import annotations

import hashlib

from mdrack.markdown.chunk_builder import (
    HARD_MAX_CHARS,
    OVERLAP_CHARS,
    SOFT_MAX_CHARS,
    TARGET_CHARS,
    build_chunks,
)
from mdrack.markdown.ir import MarkdownBlock, ParsedDocument, SectionNode


def _doc(title: str = "Test") -> ParsedDocument:
    return ParsedDocument(
        path="test.md",
        title=title,
        raw_markdown="# Test\nHello",
        frontmatter={},
        blocks=[],
        line_count=2,
        content_hash="abc",
    )


def _section(
    section_id: str = "sec_1",
    heading: str = "Section",
    heading_level: int = 2,
    heading_path: list[str] | None = None,
    blocks: list[MarkdownBlock] | None = None,
    start_line: int = 1,
    end_line: int = 10,
) -> SectionNode:
    return SectionNode(
        section_id=section_id,
        heading=heading,
        heading_level=heading_level,
        heading_path=heading_path or [heading],
        start_line=start_line,
        end_line=end_line,
        blocks=blocks or [],
    )


def _para(text: str, start: int = 1, end: int = 1) -> MarkdownBlock:
    return MarkdownBlock(
        block_id=f"b_{start}",
        kind="paragraph",
        text=text,
        start_line=start,
        end_line=end,
    )


def _code(text: str, lang: str = "python", start: int = 1, end: int = 1) -> MarkdownBlock:
    return MarkdownBlock(
        block_id=f"b_{start}",
        kind="code",
        text=text,
        start_line=start,
        end_line=end,
        code_language=lang,
    )


def _mermaid(text: str, start: int = 1, end: int = 1) -> MarkdownBlock:
    return MarkdownBlock(
        block_id=f"b_{start}",
        kind="mermaid",
        text=text,
        start_line=start,
        end_line=end,
    )


def _table(text: str, start: int = 1, end: int = 1) -> MarkdownBlock:
    return MarkdownBlock(
        block_id=f"b_{start}",
        kind="table",
        text=text,
        start_line=start,
        end_line=end,
    )


def _quote(text: str, start: int = 1, end: int = 1) -> MarkdownBlock:
    return MarkdownBlock(
        block_id=f"b_{start}",
        kind="quote",
        text=text,
        start_line=start,
        end_line=end,
    )


# ── Small section → one chunk ──────────────────────────────────────────────

def test_small_section_one_chunk() -> None:
    doc = _doc()
    sec = _section(blocks=[_para("Hello world")])
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) == 1
    assert chunks[0].content == "Hello world"
    assert chunks[0].section_id == "sec_1"
    assert chunks[0].file_id == "f1"


def test_small_section_under_soft_max() -> None:
    doc = _doc()
    text = "x" * (SOFT_MAX_CHARS - 1)
    sec = _section(blocks=[_para(text)])
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) == 1
    assert chunks[0].char_count == len(text)


# ── Large section → multiple chunks ────────────────────────────────────────

def test_large_section_multiple_chunks() -> None:
    doc = _doc()
    blocks = [_para("A" * 2000), _para("B" * 2000), _para("C" * 2000)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) >= 2


def test_large_section_respects_target() -> None:
    doc = _doc()
    blocks = [_para("A" * 2000), _para("B" * 2000), _para("C" * 2000)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    for chunk in chunks[:-1]:
        assert chunk.char_count <= TARGET_CHARS + OVERLAP_CHARS + 500


# ── Code block preservation ────────────────────────────────────────────────

def test_code_block_not_split() -> None:
    doc = _doc()
    code_text = "print('hello')" * 100  # ~1400 chars, under hard limit
    blocks = [_code(code_text)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) == 1
    assert chunks[0].content_type == "code"
    assert code_text in chunks[0].content


def test_code_block_split_when_oversized() -> None:
    doc = _doc()
    code_text = "x = 1\n" * (HARD_MAX_CHARS // 6 + 100)  # exceeds hard limit
    blocks = [_code(code_text)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.content_type == "code"


# ── Mermaid block preservation ─────────────────────────────────────────────

def test_mermaid_block_not_split() -> None:
    doc = _doc()
    mermaid_text = "graph TD\n  A-->B\n  B-->C"
    blocks = [_mermaid(mermaid_text)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) == 1
    assert chunks[0].content_type == "mermaid"
    assert mermaid_text in chunks[0].content


def test_mermaid_split_when_oversized() -> None:
    doc = _doc()
    mermaid_text = "graph TD\n" + "  A-->B\n" * (HARD_MAX_CHARS + 200)
    blocks = [_mermaid(mermaid_text)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) > 1


# ── Table preservation ─────────────────────────────────────────────────────

def test_table_not_split() -> None:
    doc = _doc()
    table_text = "| a | b |\n|---|---|\n| 1 | 2 |"
    blocks = [_table(table_text)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) == 1
    assert chunks[0].content_type == "table"
    assert table_text in chunks[0].content


def test_table_split_when_oversized() -> None:
    doc = _doc()
    table_text = ("| col |\n|---|\n" + "| val |\n") * (HARD_MAX_CHARS // 12 + 100)
    blocks = [_table(table_text)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) > 1


# ── Overlap between text chunks ────────────────────────────────────────────

def test_overlap_between_text_chunks() -> None:
    doc = _doc()
    para_a = "AAAA " * 800  # ~4000 chars
    para_b = "BBBB " * 800  # ~4000 chars
    blocks = [_para(para_a), _para(para_b)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) >= 2

    tail_of_first = para_a[-OVERLAP_CHARS:]
    assert tail_of_first in chunks[1].content


def test_overlap_not_applied_to_code() -> None:
    doc = _doc()
    code_text = "x = 1\n" * 500
    blocks = [_code(code_text)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    if len(chunks) > 1:
        assert chunks[1].content.startswith("```") or "x = 1" in chunks[1].content[:20]


# ── Chunk linking ──────────────────────────────────────────────────────────

def test_chunk_linking() -> None:
    doc = _doc()
    blocks = [_para("A" * 2000), _para("B" * 2000), _para("C" * 2000)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) >= 2

    assert chunks[0].previous_chunk_id is None
    assert chunks[0].next_chunk_id == chunks[1].chunk_id

    assert chunks[-1].next_chunk_id is None
    assert chunks[-1].previous_chunk_id == chunks[-2].chunk_id

    for i in range(1, len(chunks) - 1):
        assert chunks[i].previous_chunk_id == chunks[i - 1].chunk_id
        assert chunks[i].next_chunk_id == chunks[i + 1].chunk_id


def test_single_chunk_no_linking() -> None:
    doc = _doc()
    sec = _section(blocks=[_para("Hello")])
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) == 1
    assert chunks[0].previous_chunk_id is None
    assert chunks[0].next_chunk_id is None


# ── Content type detection ─────────────────────────────────────────────────

def test_content_type_text() -> None:
    doc = _doc()
    sec = _section(blocks=[_para("Hello")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].content_type == "text"


def test_content_type_code() -> None:
    doc = _doc()
    sec = _section(blocks=[_code("print(1)")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].content_type == "code"


def test_content_type_mermaid() -> None:
    doc = _doc()
    sec = _section(blocks=[_mermaid("graph TD\nA-->B")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].content_type == "mermaid"


def test_content_type_table() -> None:
    doc = _doc()
    sec = _section(blocks=[_table("| a | b |\n|---|---|")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].content_type == "table"


def test_content_type_quote() -> None:
    doc = _doc()
    sec = _section(blocks=[_quote("> Hello")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].content_type == "quote"


def test_content_type_mixed() -> None:
    doc = _doc()
    sec = _section(blocks=[_para("text"), _code("code")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].content_type == "mixed"


def test_code_language_preserved() -> None:
    doc = _doc()
    sec = _section(blocks=[_code("console.log('hi')", lang="javascript")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].code_language == "javascript"


# ── Chunk ID uniqueness ────────────────────────────────────────────────────

def test_chunk_ids_unique() -> None:
    doc = _doc()
    blocks = [_para("A" * 2000), _para("B" * 2000), _para("C" * 2000)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_ids_sequential() -> None:
    doc = _doc()
    blocks = [_para("A" * 2000), _para("B" * 2000), _para("C" * 2000)]
    sec = _section(blocks=blocks)
    chunks = build_chunks(doc, [sec], "f1")
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"chk_{i + 1:03d}"


def test_multiple_sections_ids_continue() -> None:
    doc = _doc()
    s1 = _section(section_id="s1", blocks=[_para("A" * 2000), _para("B" * 2000)])
    s2 = _section(section_id="s2", blocks=[_para("C" * 2000), _para("D" * 2000)])
    chunks = build_chunks(doc, [s1, s2], "f1")
    ids = [c.chunk_id for c in chunks]
    assert ids == [f"chk_{i + 1:03d}" for i in range(len(chunks))]


# ── Line ranges ────────────────────────────────────────────────────────────

def test_line_ranges_correct() -> None:
    doc = _doc()
    blocks = [_para("Hello", start=5, end=10)]
    sec = _section(blocks=blocks, start_line=5, end_line=10)
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].start_line == 5
    assert chunks[0].end_line == 10


def test_line_ranges_span_multiple_blocks() -> None:
    doc = _doc()
    blocks = [_para("A", start=1, end=3), _para("B", start=4, end=8)]
    sec = _section(blocks=blocks, start_line=1, end_line=8)
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 8


def test_large_section_line_ranges() -> None:
    doc = _doc()
    blocks = [_para("A" * 3000, start=1, end=50), _para("B" * 3000, start=51, end=100)]
    sec = _section(blocks=blocks, start_line=1, end_line=100)
    chunks = build_chunks(doc, [sec], "f1")
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.start_line >= 1
        assert chunk.end_line <= 100
        assert chunk.start_line <= chunk.end_line


# ── Embedding text includes heading path ───────────────────────────────────

def test_embedding_text_includes_heading() -> None:
    doc = _doc()
    sec = _section(heading_path=["Intro", "Basics"], blocks=[_para("Hello")])
    chunks = build_chunks(doc, [sec], "f1")
    assert "Intro > Basics" in chunks[0].embedding_text


def test_heading_path_preserved() -> None:
    doc = _doc()
    sec = _section(heading_path=["A", "B", "C"], blocks=[_para("Hello")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].heading_path == ["A", "B", "C"]


# ── Content hash ───────────────────────────────────────────────────────────

def test_content_hash_matches() -> None:
    doc = _doc()
    sec = _section(blocks=[_para("Hello")])
    chunks = build_chunks(doc, [sec], "f1")
    expected = hashlib.sha256(b"Hello").hexdigest()
    assert chunks[0].content_hash == expected


# ── Empty sections ─────────────────────────────────────────────────────────

def test_empty_section_produces_no_chunks() -> None:
    doc = _doc()
    sec = _section(blocks=[])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks == []


# ── No sections ────────────────────────────────────────────────────────────

def test_no_sections_produces_no_chunks() -> None:
    doc = _doc()
    chunks = build_chunks(doc, [], "f1")
    assert chunks == []


# ── Multiple sections ──────────────────────────────────────────────────────

def test_multiple_sections_produce_chunks() -> None:
    doc = _doc()
    s1 = _section(section_id="s1", blocks=[_para("Section 1")])
    s2 = _section(section_id="s2", blocks=[_para("Section 2")])
    chunks = build_chunks(doc, [s1, s2], "f1")
    assert len(chunks) == 2
    assert chunks[0].section_id == "s1"
    assert chunks[1].section_id == "s2"
    assert chunks[0].file_id == "f1"
    assert chunks[1].file_id == "f1"


# ── Token estimate ─────────────────────────────────────────────────────────

def test_token_estimate_present() -> None:
    doc = _doc()
    sec = _section(blocks=[_para("Hello world")])
    chunks = build_chunks(doc, [sec], "f1")
    assert chunks[0].token_estimate is not None
    assert chunks[0].token_estimate > 0
