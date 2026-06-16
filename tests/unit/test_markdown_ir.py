"""Tests for Document IR models."""

from mdrack.markdown.ir import FinalChunk, MarkdownBlock, ParsedDocument, SectionNode


def test_markdown_block_creation() -> None:
    block = MarkdownBlock(
        block_id="b1",
        kind="heading",
        text="# Hello",
        start_line=1,
        end_line=1,
        heading_level=1,
    )
    assert block.kind == "heading"
    assert block.heading_level == 1


def test_section_node_defaults() -> None:
    section = SectionNode(
        section_id="s1",
        heading="Intro",
        heading_level=2,
        heading_path=["Intro"],
        start_line=1,
        end_line=50,
    )
    assert section.blocks == []
    assert section.children == []


def test_parsed_document_creation() -> None:
    doc = ParsedDocument(
        path="docs/test.md",
        title="Test",
        raw_markdown="# Test\nHello",
        frontmatter={},
        blocks=[],
        line_count=2,
        content_hash="abc123",
    )
    assert doc.line_count == 2
    assert doc.frontmatter == {}


def test_final_chunk_defaults() -> None:
    chunk = FinalChunk(
        chunk_id="chk_1",
        file_id="file_1",
        section_id="sec_1",
        chunk_index=0,
        content="Hello world",
        embedding_text="Hello world",
        heading_path=["Intro"],
        content_type="text",
        code_language=None,
        start_line=1,
        end_line=10,
        char_count=11,
        token_estimate=None,
        content_hash="hash1",
        embedding_text_hash="hash2",
    )
    assert chunk.previous_chunk_id is None
    assert chunk.next_chunk_id is None
    assert chunk.block_ranges_json is None
