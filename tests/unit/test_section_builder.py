"""Tests for section builder."""

from __future__ import annotations

from mdrack.markdown.ir import MarkdownBlock, ParsedDocument
from mdrack.markdown.section_builder import build_sections


def _heading(text: str, level: int, start: int, end: int | None = None) -> MarkdownBlock:
    """Create a heading block."""
    return MarkdownBlock(
        block_id=f"h_{start}",
        kind="heading",
        text=f"{'#' * level} {text}",
        start_line=start,
        end_line=end or start,
        heading_level=level,
    )


def _para(text: str, start: int, end: int | None = None) -> MarkdownBlock:
    """Create a paragraph block."""
    return MarkdownBlock(
        block_id=f"p_{start}",
        kind="paragraph",
        text=text,
        start_line=start,
        end_line=end or start,
    )


def _doc(
    path: str = "test.md",
    blocks: list[MarkdownBlock] | None = None,
    line_count: int = 10,
) -> ParsedDocument:
    """Create a minimal ParsedDocument."""
    return ParsedDocument(
        path=path,
        title="Test",
        raw_markdown="",
        frontmatter={},
        blocks=blocks or [],
        line_count=line_count,
        content_hash="abc",
    )


# ── Simple H1 + H2 structure ───────────────────────────────────────────────

def test_simple_h1_h2() -> None:
    blocks = [
        _heading("Document Title", 1, 1),
        _para("Intro paragraph.", 2),
        _heading("Section One", 2, 5),
        _para("Content one.", 6),
        _heading("Section Two", 2, 10),
        _para("Content two.", 11),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    # Expect two sections (H2s) plus maybe a title section
    # According to spec: H1 is title, not a section boundary
    # So we should have two sections (Section One, Section Two)
    # Title section may or may not exist; we'll be flexible
    headings = [s.heading for s in sections]
    assert "Section One" in headings
    assert "Section Two" in headings
    # Ensure title not counted as a section boundary
    # (If there is a title section, it's okay)
    for sec in sections:
        if sec.heading == "Document Title":
            assert sec.heading_level == 1
            # Title section should contain the H1 block and maybe the intro paragraph
            assert any(b.kind == "heading" for b in sec.blocks)


def test_simple_h1_h2_blocks_assigned() -> None:
    blocks = [
        _heading("Title", 1, 1),
        _para("Intro.", 2),
        _heading("Section A", 2, 5),
        _para("A content.", 6),
        _heading("Section B", 2, 10),
        _para("B content.", 11),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    # Find Section A and Section B
    sec_a = next((s for s in sections if s.heading == "Section A"), None)
    sec_b = next((s for s in sections if s.heading == "Section B"), None)
    assert sec_a is not None
    assert sec_b is not None

    # Section A should have heading block and paragraph block
    assert any(b.kind == "heading" and b.heading_level == 2 for b in sec_a.blocks)
    assert any(b.kind == "paragraph" and b.text == "A content." for b in sec_a.blocks)

    # Section B should have heading block and paragraph block
    assert any(b.kind == "heading" and b.heading_level == 2 for b in sec_b.blocks)
    assert any(b.kind == "paragraph" and b.text == "B content." for b in sec_b.blocks)


# ── Nested H2 > H3 > H4 ───────────────────────────────────────────────────

def test_nested_h2_h3_h4() -> None:
    blocks = [
        _heading("Architecture", 2, 1),
        _para("Arch intro.", 2),
        _heading("Retrieval", 3, 5),
        _para("Retrieval details.", 6),
        _heading("Neighbor Chunks", 4, 10),
        _para("Neighbor details.", 11),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    # Expect three sections: Architecture, Retrieval, Neighbor Chunks
    headings = [s.heading for s in sections]
    assert headings == ["Architecture", "Retrieval", "Neighbor Chunks"]

    # Check heading paths
    sec_arch = sections[0]
    sec_ret = sections[1]
    sec_nb = sections[2]

    assert sec_arch.heading_path == ["Architecture"]
    assert sec_ret.heading_path == ["Architecture", "Retrieval"]
    assert sec_nb.heading_path == ["Architecture", "Retrieval", "Neighbor Chunks"]


def test_nested_h2_h3_h4_children() -> None:
    blocks = [
        _heading("Architecture", 2, 1),
        _para("Arch intro.", 2),
        _heading("Retrieval", 3, 5),
        _para("Retrieval details.", 6),
        _heading("Neighbor Chunks", 4, 10),
        _para("Neighbor details.", 11),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    # Architecture should have children: Retrieval
    assert len(sections[0].children) == 1
    assert sections[0].children[0].heading == "Retrieval"

    # Retrieval should have children: Neighbor Chunks
    assert len(sections[0].children[0].children) == 1
    assert sections[0].children[0].children[0].heading == "Neighbor Chunks"


# ── H5 stays inside H4 section ─────────────────────────────────────────────

def test_h5_stays_inside_h4() -> None:
    blocks = [
        _heading("Architecture", 2, 1),
        _para("Arch intro.", 2),
        _heading("Retrieval", 3, 5),
        _para("Retrieval details.", 6),
        _heading("Neighbor Chunks", 4, 10),
        _para("Neighbor details.", 11),
        _heading("Deep Note", 5, 15),
        _para("Deep note content.", 16),
        _heading("Another Deep Note", 5, 20),
        _para("Another deep note.", 21),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    # Expect three sections (H2, H3, H4) – H5 should not create new sections
    headings = [s.heading for s in sections]
    assert headings == ["Architecture", "Retrieval", "Neighbor Chunks"]

    # Neighbor Chunks section should contain H5 blocks
    sec_nb = sections[2]
    heading_texts = [b.text.lstrip("#").strip() for b in sec_nb.blocks if b.kind == "heading"]
    assert "Deep Note" in heading_texts
    assert "Another Deep Note" in heading_texts

    # No section should have heading_level > 4
    for sec in sections:
        assert sec.heading_level <= 4


# ── No headings → synthetic section ────────────────────────────────────────

def test_no_headings_synthetic_section() -> None:
    blocks = [
        _para("Paragraph one.", 1),
        _para("Paragraph two.", 3),
        _para("Paragraph three.", 5),
    ]
    doc = _doc(path="my_notes.md", blocks=blocks, line_count=7)
    sections = build_sections(doc)

    assert len(sections) == 1
    sec = sections[0]
    # Should use filename stem
    assert sec.heading == "my_notes"
    assert sec.heading_level == 1
    assert sec.heading_path == []
    # Should contain all blocks
    assert len(sec.blocks) == 3
    # Line range should cover all blocks
    assert sec.start_line == 1
    assert sec.end_line == 5


def test_no_headings_with_h1_only() -> None:
    blocks = [
        _heading("Only Title", 1, 1),
        _para("Paragraph one.", 2),
        _para("Paragraph two.", 4),
    ]
    doc = _doc(path="doc.md", blocks=blocks, line_count=6)
    sections = build_sections(doc)

    # H1 only, no H2+ → synthetic section with H1 as heading
    assert len(sections) == 1
    sec = sections[0]
    assert sec.heading == "Only Title"
    assert sec.heading_level == 1
    assert sec.heading_path == []
    assert len(sec.blocks) == 3


# ── heading_path computation ────────────────────────────────────────────────

def test_heading_path_computation() -> None:
    blocks = [
        _heading("A", 2, 1),
        _para("A para.", 2),
        _heading("B", 3, 5),
        _para("B para.", 6),
        _heading("C", 4, 10),
        _para("C para.", 11),
        _heading("D", 3, 15),
        _para("D para.", 16),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    # Expect four sections: A, B, C, D
    assert len(sections) == 4
    assert sections[0].heading_path == ["A"]
    assert sections[1].heading_path == ["A", "B"]
    assert sections[2].heading_path == ["A", "B", "C"]
    # D is a new H3 under A, path should be ["A", "D"]
    assert sections[3].heading_path == ["A", "D"]


# ── section_id uniqueness ───────────────────────────────────────────────────

def test_section_id_uniqueness() -> None:
    blocks = [
        _heading("Section 1", 2, 1),
        _para("Content.", 2),
        _heading("Section 2", 2, 5),
        _para("Content.", 6),
        _heading("Section 3", 2, 10),
        _para("Content.", 11),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    ids = [s.section_id for s in sections]
    assert len(ids) == len(set(ids))
    # IDs should be sequential (prefixed with file_id)
    assert ids == ["unknown_sec_001", "unknown_sec_002", "unknown_sec_003"]


def test_section_id_unique_with_nesting() -> None:
    blocks = [
        _heading("A", 2, 1),
        _para("A.", 2),
        _heading("B", 3, 5),
        _para("B.", 6),
        _heading("C", 2, 10),
        _para("C.", 11),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    ids = [s.section_id for s in sections]
    assert len(ids) == len(set(ids))


# ── blocks assigned to correct sections ─────────────────────────────────────

def test_blocks_assigned_to_correct_sections() -> None:
    blocks = [
        _heading("Intro", 2, 1),
        _para("Intro paragraph.", 2),
        _para("Intro paragraph 2.", 3),
        _heading("Body", 2, 5),
        _para("Body paragraph.", 6),
        _para("Body paragraph 2.", 7),
        _heading("Conclusion", 2, 9),
        _para("Conclusion paragraph.", 10),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    assert len(sections) == 3

    # Intro should have 3 blocks (heading + 2 paragraphs)
    assert len(sections[0].blocks) == 3
    # Body should have 3 blocks
    assert len(sections[1].blocks) == 3
    # Conclusion should have 2 blocks
    assert len(sections[2].blocks) == 2


# ── line ranges are correct ────────────────────────────────────────────────

def test_line_ranges_correct() -> None:
    blocks = [
        _heading("Section A", 2, 1),
        _para("Content A.", 2, 3),
        _heading("Section B", 2, 5),
        _para("Content B.", 6, 8),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    sec_a = sections[0]
    sec_b = sections[1]

    # Section A: heading at line 1, paragraph ends at line 3
    assert sec_a.start_line == 1
    assert sec_a.end_line == 3

    # Section B: heading at line 5, paragraph ends at line 8
    assert sec_b.start_line == 5
    assert sec_b.end_line == 8


def test_line_ranges_span_multiple_blocks() -> None:
    blocks = [
        _heading("Section", 2, 1),
        _para("Para 1.", 2, 4),
        _para("Para 2.", 5, 7),
        _para("Para 3.", 8, 10),
    ]
    doc = _doc(blocks=blocks)
    sections = build_sections(doc)

    sec = sections[0]
    assert sec.start_line == 1
    assert sec.end_line == 10


# ── empty document ─────────────────────────────────────────────────────────

def test_empty_document() -> None:
    doc = _doc(blocks=[], line_count=0)
    sections = build_sections(doc)
    # Should create synthetic section
    assert len(sections) == 1
    sec = sections[0]
    assert sec.heading == "test"  # filename stem
    assert sec.blocks == []


# ── fixture: nested_headings.md ────────────────────────────────────────────

def test_fixture_nested_headings() -> None:
    """Test with a realistic nested heading structure."""
    blocks = [
        _heading("Document Title", 1, 1),
        _para("Intro paragraph.", 3),
        _heading("Architecture", 2, 5),
        _para("Details about architecture.", 7),
        _heading("Retrieval", 3, 9),
        _para("Retrieval specifics.", 11),
        _heading("Neighbor Chunks", 4, 13),
        _para("How neighbor chunks work.", 15),
        _heading("Deep Note", 5, 17),
        _para("Some deep note.", 19),
        _heading("Another Deep Note", 5, 21),
        _para("Another deep note.", 23),
        _heading("Implementation", 2, 25),
        _para("Implementation details.", 27),
        _heading("Setup", 3, 29),
        _para("Setup steps.", 31),
        _heading("Configuration", 3, 33),
        _para("Config details.", 35),
    ]
    doc = _doc(path="nested_headings.md", blocks=blocks, line_count=36)
    sections = build_sections(doc)

    # Expect five sections: Architecture, Retrieval, Neighbor Chunks,
    # Implementation, Setup, Configuration
    headings = [s.heading for s in sections]
    assert headings == [
        "Architecture",
        "Retrieval",
        "Neighbor Chunks",
        "Implementation",
        "Setup",
        "Configuration",
    ]

    # Check heading paths
    assert sections[0].heading_path == ["Architecture"]
    assert sections[1].heading_path == ["Architecture", "Retrieval"]
    assert sections[2].heading_path == ["Architecture", "Retrieval", "Neighbor Chunks"]
    assert sections[3].heading_path == ["Implementation"]
    assert sections[4].heading_path == ["Implementation", "Setup"]
    assert sections[5].heading_path == ["Implementation", "Configuration"]


# ── fixture: no_headings.md ────────────────────────────────────────────────

def test_fixture_no_headings() -> None:
    blocks = [
        _para("This is a paragraph without any headings.", 1),
        _para("Another paragraph.", 3),
        _para("Third paragraph with some text.", 5),
    ]
    doc = _doc(path="no_headings.md", blocks=blocks, line_count=6)
    sections = build_sections(doc)

    # Should create synthetic section from filename
    assert len(sections) == 1
    sec = sections[0]
    assert sec.heading == "no_headings"
    assert sec.heading_level == 1
    assert sec.heading_path == []
    assert len(sec.blocks) == 3
    assert sec.start_line == 1
    assert sec.end_line == 5
