"""Text extraction for non-Markdown sources (PDF, DOCX).

Markdown files are read as-is. PDF/DOCX require optional extras:
    pip install "mdrack[extract]"
Extracted text is fed to the regular Markdown pipeline, so headings and
paragraphs become sections/chunks like in .md files.
"""

from __future__ import annotations

from pathlib import Path

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}


def extract_text(path: Path, encoding: str = "utf-8") -> str:
    """Return document text for a supported file."""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding=encoding)
    if suffix in PDF_SUFFIXES:
        return _extract_pdf(path)
    if suffix in DOCX_SUFFIXES:
        return _extract_docx(path)
    raise ValueError(f"unsupported file type: {path.suffix}")


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "PDF support requires the 'extract' extra: pip install 'mdrack[extract]'"
        ) from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def _extract_docx(path: Path) -> str:
    try:
        from docx import Document
        from docx.table import Table
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "DOCX support requires the 'extract' extra: pip install 'mdrack[extract]'"
        ) from exc

    document = Document(str(path))
    lines: list[str] = []
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
            continue
        text = block.text.strip()
        if not text:
            continue
        style = (block.style.name or "").lower()
        if style.startswith("heading"):
            level_text = "".join(ch for ch in style if ch.isdigit())
            level = int(level_text) if level_text else 2
            lines.append("#" * max(1, min(level, 6)) + " " + text)
        else:
            lines.append(text)
        lines.append("")
    return "\n".join(lines).strip()
