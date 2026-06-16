"""Tests for Markdown parser."""

from __future__ import annotations

from pathlib import Path

from mdrack.markdown.parser import parse_markdown

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "markdown_basic"


def _load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class TestHeadingParsing:
    def test_simple_heading(self) -> None:
        raw = "# Hello World\n\nSome text."
        doc = parse_markdown("test.md", raw)
        headings = [b for b in doc.blocks if b.kind == "heading"]
        assert len(headings) == 1
        assert headings[0].heading_level == 1
        assert headings[0].text == "# Hello World"
        assert headings[0].start_line == 1
        assert headings[0].end_line == 1

    def test_multiple_heading_levels(self) -> None:
        raw = "# H1\n## H2\n### H3\n#### H4\n##### H5\n###### H6"
        doc = parse_markdown("test.md", raw)
        headings = [b for b in doc.blocks if b.kind == "heading"]
        assert len(headings) == 6
        for idx, h in enumerate(headings, start=1):
            assert h.heading_level == idx

    def test_title_from_h1(self) -> None:
        raw = "# My Title\n\nBody."
        doc = parse_markdown("other.md", raw)
        assert doc.title == "My Title"

    def test_title_from_filename_when_no_h1(self) -> None:
        raw = "## Not H1\n\nBody."
        doc = parse_markdown("my_doc.md", raw)
        assert doc.title == "my_doc"


class TestCodeBlockParsing:
    def test_code_block_with_language(self) -> None:
        raw = "```python\ndef foo():\n    pass\n```"
        doc = parse_markdown("test.md", raw)
        code_blocks = [b for b in doc.blocks if b.kind == "code"]
        assert len(code_blocks) == 1
        assert code_blocks[0].code_language == "python"
        assert "def foo():" in code_blocks[0].text
        assert code_blocks[0].start_line == 1
        assert code_blocks[0].end_line == 4

    def test_code_block_without_language(self) -> None:
        raw = "```\nsome code\n```"
        doc = parse_markdown("test.md", raw)
        code_blocks = [b for b in doc.blocks if b.kind == "code"]
        assert len(code_blocks) == 1
        assert code_blocks[0].code_language is None

    def test_fixture_code_blocks(self) -> None:
        raw = _load("code_blocks.md")
        doc = parse_markdown("code_blocks.md", raw)
        code_blocks = [b for b in doc.blocks if b.kind == "code"]
        assert len(code_blocks) == 3
        languages = {b.code_language for b in code_blocks}
        assert "python" in languages
        assert "javascript" in languages
        assert None in languages


class TestMermaidDetection:
    def test_mermaid_block(self) -> None:
        raw = "```mermaid\ngraph TD\n    A --> B\n```"
        doc = parse_markdown("test.md", raw)
        mermaid_blocks = [b for b in doc.blocks if b.kind == "mermaid"]
        assert len(mermaid_blocks) == 1
        assert mermaid_blocks[0].code_language == "mermaid"
        assert "graph TD" in mermaid_blocks[0].text

    def test_fixture_mermaid(self) -> None:
        raw = _load("mermaid.md")
        doc = parse_markdown("mermaid.md", raw)
        mermaid_blocks = [b for b in doc.blocks if b.kind == "mermaid"]
        assert len(mermaid_blocks) == 1


class TestTableDetection:
    def test_single_table(self) -> None:
        raw = "| A | B |\n|---|---|\n| 1 | 2 |"
        doc = parse_markdown("test.md", raw)
        table_blocks = [b for b in doc.blocks if b.kind == "table"]
        assert len(table_blocks) == 1
        assert table_blocks[0].start_line == 1
        assert table_blocks[0].end_line == 3

    def test_fixture_tables(self) -> None:
        raw = _load("tables.md")
        doc = parse_markdown("tables.md", raw)
        table_blocks = [b for b in doc.blocks if b.kind == "table"]
        assert len(table_blocks) == 2


class TestFrontmatterParsing:
    def test_frontmatter_present(self) -> None:
        raw = _load("frontmatter.md")
        doc = parse_markdown("frontmatter.md", raw)
        assert doc.frontmatter["title"] == "My Article"
        assert doc.frontmatter["author"] == "Test"
        assert doc.frontmatter["tags"] == ["markdown", "parser", "test"]

    def test_frontmatter_absent(self) -> None:
        raw = "# Title\n\nBody."
        doc = parse_markdown("test.md", raw)
        assert doc.frontmatter == {}

    def test_title_from_h1_after_frontmatter(self) -> None:
        raw = "---\ntitle: ignored\n---\n\n# Real Title\n\nBody."
        doc = parse_markdown("test.md", raw)
        assert doc.title == "Real Title"


class TestBlockquoteDetection:
    def test_blockquote(self) -> None:
        raw = "> First line\n> Second line"
        doc = parse_markdown("test.md", raw)
        quotes = [b for b in doc.blocks if b.kind == "quote"]
        assert len(quotes) == 1
        assert quotes[0].start_line == 1
        assert quotes[0].end_line == 2
        assert "First line" in quotes[0].text

    def test_blockquote_mixed_with_paragraph(self) -> None:
        raw = "Paragraph.\n\n> Quote here.\n\nNext paragraph."
        doc = parse_markdown("test.md", raw)
        quotes = [b for b in doc.blocks if b.kind == "quote"]
        paragraphs = [b for b in doc.blocks if b.kind == "paragraph"]
        assert len(quotes) == 1
        assert len(paragraphs) == 2


class TestLineNumbers:
    def test_accurate_line_numbers(self) -> None:
        raw = "# Heading\n\nParagraph here.\n\n```python\ncode()\n```"
        doc = parse_markdown("test.md", raw)
        # Heading at line 1
        h = [b for b in doc.blocks if b.kind == "heading"][0]
        assert h.start_line == 1
        assert h.end_line == 1
        # Paragraph at line 3
        p = [b for b in doc.blocks if b.kind == "paragraph"][0]
        assert p.start_line == 3
        assert p.end_line == 3
        # Code at lines 5-7
        c = [b for b in doc.blocks if b.kind == "code"][0]
        assert c.start_line == 5
        assert c.end_line == 7

    def test_fixture_simple_line_numbers(self) -> None:
        raw = _load("simple.md")
        doc = parse_markdown("simple.md", raw)
        assert doc.line_count == len(raw.split("\n"))
        headings = [b for b in doc.blocks if b.kind == "heading"]
        assert headings[0].start_line == 1  # # My Document
        assert headings[1].start_line == 5  # ## Section One


class TestContentHash:
    def test_content_hash_deterministic(self) -> None:
        raw = "# Title\n\nBody text."
        doc1 = parse_markdown("test.md", raw)
        doc2 = parse_markdown("test.md", raw)
        assert doc1.content_hash == doc2.content_hash

    def test_content_hash_differs_on_change(self) -> None:
        doc1 = parse_markdown("test.md", "# Title\n\nBody.")
        doc2 = parse_markdown("test.md", "# Title\n\nDifferent body.")
        assert doc1.content_hash != doc2.content_hash

    def test_content_hash_is_sha256(self) -> None:
        import hashlib

        raw = "# Test"
        doc = parse_markdown("test.md", raw)
        expected = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        assert doc.content_hash == expected


class TestBlockIds:
    def test_block_ids_sequential(self) -> None:
        raw = "# H1\n\nPara.\n\n> Quote."
        doc = parse_markdown("test.md", raw)
        ids = [b.block_id for b in doc.blocks]
        assert ids == ["blk_001", "blk_002", "blk_003"]

    def test_block_ids_unique(self) -> None:
        raw = "# H1\n\nPara1.\n\nPara2.\n\n> Q."
        doc = parse_markdown("test.md", raw)
        ids = [b.block_id for b in doc.blocks]
        assert len(ids) == len(set(ids))


class TestParagraphParsing:
    def test_paragraph_text(self) -> None:
        raw = "Hello world.\nThis is a paragraph."
        doc = parse_markdown("test.md", raw)
        paragraphs = [b for b in doc.blocks if b.kind == "paragraph"]
        assert len(paragraphs) == 1
        assert "Hello world." in paragraphs[0].text
        assert "This is a paragraph." in paragraphs[0].text


class TestListParsing:
    def test_unordered_list(self) -> None:
        raw = "- Item one\n- Item two\n- Item three"
        doc = parse_markdown("test.md", raw)
        lists = [b for b in doc.blocks if b.kind == "list"]
        assert len(lists) == 1
        assert lists[0].start_line == 1
        assert lists[0].end_line == 3

    def test_ordered_list(self) -> None:
        raw = "1. First\n2. Second\n3. Third"
        doc = parse_markdown("test.md", raw)
        lists = [b for b in doc.blocks if b.kind == "list"]
        assert len(lists) == 1

    def test_list_with_blank_line(self) -> None:
        raw = "- A\n- B\n\n- C"
        doc = parse_markdown("test.md", raw)
        lists = [b for b in doc.blocks if b.kind == "list"]
        assert len(lists) == 1


class TestEdgeCases:
    def test_empty_document(self) -> None:
        doc = parse_markdown("empty.md", "")
        assert doc.blocks == []
        assert doc.line_count == 1  # "".split("\n") -> [""]
        assert doc.frontmatter == {}

    def test_only_frontmatter(self) -> None:
        raw = "---\ntitle: X\n---"
        doc = parse_markdown("test.md", raw)
        assert doc.frontmatter["title"] == "X"
        assert doc.blocks == []

    def test_preserves_order(self) -> None:
        raw = "# H1\n\nPara.\n\n```python\ncode()\n```"
        doc = parse_markdown("test.md", raw)
        kinds = [b.kind for b in doc.blocks]
        assert kinds == ["heading", "paragraph", "code"]
