"""Build heading tree and sections from parsed Markdown blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mdrack.markdown.ir import MarkdownBlock, ParsedDocument, SectionNode


def _make_section_id(file_id: str, counter: int) -> str:
    """Generate a unique section ID scoped to a file."""
    return f"{file_id}_sec_{counter:03d}"


@dataclass
class _SectionBuilder:
    """Mutable helper for building sections before converting to frozen SectionNode."""

    section_id: str
    heading: str
    heading_level: int
    heading_path: list[str]
    start_line: int
    end_line: int
    blocks: list[MarkdownBlock] = field(default_factory=list)
    children: list[_SectionBuilder] = field(default_factory=list)

    def to_node(self) -> SectionNode:
        """Convert to immutable SectionNode."""
        return SectionNode(
            section_id=self.section_id,
            heading=self.heading,
            heading_level=self.heading_level,
            heading_path=list(self.heading_path),
            start_line=self.start_line,
            end_line=self.end_line,
            blocks=list(self.blocks),
            children=[c.to_node() for c in self.children],
        )


def build_sections(doc: ParsedDocument, file_id: str = "unknown") -> list[SectionNode]:
    """Build section tree from parsed document blocks.

    Rules:
    - H1 is treated as the document title, NOT a section boundary (unless there are no H2+).
    - H2-H4 create section boundaries.
    - H5-H6 stay inside their parent H2-H4 section.
    - If no headings exist, create one synthetic section with heading = filename stem.
    - heading_path is a breadcrumb of ancestor headings (H2-H4 only).
    - Blocks between headings belong to the section they follow.
    - start_line/end_line cover all blocks in the section.
    """
    blocks = doc.blocks
    if not blocks:
        # Empty document: create synthetic section
        filename_stem = Path(doc.path).stem if doc.path else "document"
        return [
            SectionNode(
                section_id=_make_section_id(file_id, 1),
                heading=filename_stem,
                heading_level=1,
                heading_path=[],
                start_line=1,
                end_line=doc.line_count or 1,
                blocks=[],
                children=[],
            )
        ]

    # Identify heading blocks with their levels
    heading_blocks = [
        (i, block)
        for i, block in enumerate(blocks)
        if block.kind == "heading" and block.heading_level is not None
    ]

    # Separate H1 blocks (level 1) and section-creating headings (level 2-4)
    h1_blocks = [
        (i, b) for i, b in heading_blocks
        if b.heading_level is not None and b.heading_level == 1
    ]
    section_headings = [
        (i, b) for i, b in heading_blocks
        if b.heading_level is not None and 2 <= b.heading_level <= 4
    ]

    # If there are no section-creating headings (H2-H4), create synthetic section
    if not section_headings:
        # Use H1 as heading if exists, otherwise filename stem
        if h1_blocks:
            first_h1_idx, first_h1_block = h1_blocks[0]
            heading_text = first_h1_block.text.lstrip("#").strip()
            start_line = blocks[0].start_line
            end_line = blocks[-1].end_line
            return [
                SectionNode(
                    section_id=_make_section_id(file_id, 1),
                    heading=heading_text,
                    heading_level=1,
                    heading_path=[],
                    start_line=start_line,
                    end_line=end_line,
                    blocks=list(blocks),
                    children=[],
                )
            ]
        else:
            filename_stem = Path(doc.path).stem if doc.path else "document"
            start_line = blocks[0].start_line
            end_line = blocks[-1].end_line
            return [
                SectionNode(
                    section_id=_make_section_id(file_id, 1),
                    heading=filename_stem,
                    heading_level=1,
                    heading_path=[],
                    start_line=start_line,
                    end_line=end_line,
                    blocks=list(blocks),
                    children=[],
                )
            ]

    # There are H2-H4 headings: build sections using two-pass approach

    # Pass 1: Identify section boundaries and compute block ranges
    # Each section starts at its heading block and ends before the next section heading
    # (or at end of document for the last section)
    section_counter = 0
    top_builders: list[_SectionBuilder] = []
    all_builders: list[_SectionBuilder] = []
    # Stack holds (builder, heading_level) for open sections
    stack: list[_SectionBuilder] = []

    # Track blocks that belong before any H2-H4 heading (title/preamble blocks)
    title_blocks: list[MarkdownBlock] = []

    # Process blocks in order, collecting blocks for each section
    current_builder: _SectionBuilder | None = None

    for idx, block in enumerate(blocks):
        is_heading = block.kind == "heading" and block.heading_level is not None
        if is_heading:
            level = block.heading_level
            assert level is not None  # guaranteed by is_heading check

            if level == 1:
                # H1: treat as title, not a section boundary when H2+ exist
                # Since we are in the branch where section_headings is not empty,
                # H1 is just a block in the current section (or title_blocks)
                if current_builder is not None:
                    current_builder.blocks.append(block)
                else:
                    title_blocks.append(block)
                continue

            if 2 <= level <= 4:
                # Close any sections on stack with level >= current level
                while stack and stack[-1].heading_level >= level:
                    closed = stack.pop()
                    closed.end_line = blocks[idx - 1].end_line if idx > 0 else block.start_line

                # Compute heading_path from stack (ancestors)
                ancestor_path = [s.heading for s in stack]
                heading_text = block.text.lstrip("#").strip()
                new_heading_path = ancestor_path + [heading_text]

                # Create new section builder
                section_counter += 1
                new_builder = _SectionBuilder(
                    section_id=_make_section_id(file_id, section_counter),
                    heading=heading_text,
                    heading_level=level,
                    heading_path=list(new_heading_path),
                    start_line=block.start_line,
                    end_line=block.end_line,  # will be updated
                )
                new_builder.blocks.append(block)

                all_builders.append(new_builder)

                # Push onto stack
                stack.append(new_builder)

                # If stack depth == 1, this is a top-level section
                if len(stack) == 1:
                    top_builders.append(new_builder)
                else:
                    # Child of the section at stack[-2]
                    stack[-2].children.append(new_builder)

                current_builder = new_builder
                continue

            # H5-H6: stay inside current section
            if current_builder is not None:
                current_builder.blocks.append(block)
            else:
                title_blocks.append(block)
            continue

        # Not a heading block: add to current section
        if current_builder is not None:
            current_builder.blocks.append(block)
        else:
            title_blocks.append(block)

    # Close any remaining open sections
    while stack:
        closed = stack.pop()
        closed.end_line = blocks[-1].end_line

    # Convert mutable builders to immutable SectionNodes (flat list in document order)
    return [b.to_node() for b in all_builders]
