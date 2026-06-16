"""Tests for embedding text builder and hash function."""

from mdrack.markdown.embedding_text import build_embedding_text, hash_embedding_text
from mdrack.markdown.ir import FinalChunk, ParsedDocument


def _make_doc(**kwargs: object) -> ParsedDocument:
    defaults: dict[str, object] = {
        "path": "docs/guide/setup.md",
        "title": "Setup Guide",
        "raw_markdown": "",
        "frontmatter": {},
        "blocks": [],
        "line_count": 0,
        "content_hash": "abc",
    }
    defaults.update(kwargs)
    return ParsedDocument(**defaults)  # type: ignore[arg-type]


def _make_chunk(**kwargs: object) -> FinalChunk:
    defaults: dict[str, object] = {
        "chunk_id": "chk_1",
        "file_id": "file_1",
        "section_id": "sec_1",
        "chunk_index": 0,
        "content": "Some chunk content here.",
        "embedding_text": "",
        "heading_path": ["Setup", "Installation"],
        "content_type": "text",
        "code_language": None,
        "start_line": 1,
        "end_line": 10,
        "char_count": 100,
        "token_estimate": None,
        "content_hash": "ch1",
        "embedding_text_hash": "ch2",
    }
    defaults.update(kwargs)
    return FinalChunk(**defaults)  # type: ignore[arg-type]


def test_embedding_text_contains_document_title() -> None:
    doc = _make_doc(title="My Great Doc")
    chunk = _make_chunk()
    result = build_embedding_text(chunk, doc)
    assert "Document title: My Great Doc" in result


def test_embedding_text_contains_path() -> None:
    doc = _make_doc(path="notes/deep/nested.md")
    chunk = _make_chunk()
    result = build_embedding_text(chunk, doc)
    assert "Path: notes/deep/nested.md" in result


def test_embedding_text_contains_heading_path() -> None:
    doc = _make_doc()
    chunk = _make_chunk(heading_path=["Section A", "Subsection B"])
    result = build_embedding_text(chunk, doc)
    assert "Heading path: Section A > Subsection B" in result


def test_embedding_text_contains_content_type() -> None:
    doc = _make_doc()
    chunk = _make_chunk(content_type="code")
    result = build_embedding_text(chunk, doc)
    assert "Content type: code" in result


def test_embedding_text_contains_chunk_content() -> None:
    doc = _make_doc()
    chunk = _make_chunk(content="The actual content text.")
    result = build_embedding_text(chunk, doc)
    assert result.endswith("The actual content text.")


def test_heading_path_formatting() -> None:
    doc = _make_doc()
    chunk = _make_chunk(heading_path=["H1", "H2", "H3"])
    result = build_embedding_text(chunk, doc)
    assert "Heading path: H1 > H2 > H3" in result


def test_empty_heading_path() -> None:
    doc = _make_doc()
    chunk = _make_chunk(heading_path=[])
    result = build_embedding_text(chunk, doc)
    assert "Heading path: []" in result


def test_embedding_text_format_structure() -> None:
    doc = _make_doc(title="T", path="p.md")
    chunk = _make_chunk(heading_path=["H1"], content_type="text", content="body")
    result = build_embedding_text(chunk, doc)
    lines = result.split("\n")
    assert lines[0] == "Document title: T"
    assert lines[1] == "Path: p.md"
    assert lines[2] == "Heading path: H1"
    assert lines[3] == "Content type: text"
    assert lines[4] == ""
    assert lines[5] == "body"


def test_hash_embedding_text_is_deterministic() -> None:
    text = "some embedding text"
    assert hash_embedding_text(text) == hash_embedding_text(text)


def test_hash_embedding_text_correct_length() -> None:
    digest = hash_embedding_text("anything")
    assert len(digest) == 64


def test_hash_embedding_text_differs_for_different_input() -> None:
    h1 = hash_embedding_text("text A")
    h2 = hash_embedding_text("text B")
    assert h1 != h2
