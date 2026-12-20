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
XLSX_SUFFIXES = {".xlsx", ".xlsm"}
PPTX_SUFFIXES = {".pptx"}
CSV_SUFFIXES = {".csv"}


def extract_text(path: Path, encoding: str = "utf-8") -> str:
    """Return document text for a supported file."""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding=encoding)
    if suffix in PDF_SUFFIXES:
        return _extract_pdf(path)
    if suffix in DOCX_SUFFIXES:
        return _extract_docx(path)
    if suffix in XLSX_SUFFIXES:
        return _extract_xlsx(path)
    if suffix in PPTX_SUFFIXES:
        return _extract_pptx(path)
    if suffix in CSV_SUFFIXES:
        return _extract_csv(path)
    raise ValueError(f"unsupported file type: {path.suffix}")


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "PDF support requires the 'extract' extra: pip install 'mdrack[extract]'"
        ) from exc

    reader = PdfReader(str(path))
    texts = [(page.extract_text() or "").strip() for page in reader.pages]
    need_ocr = [index for index, text in enumerate(texts) if len(text) < 3]
    if need_ocr and not any(texts):
        from .ocr import ocr_available

        if not ocr_available():
            raise RuntimeError(
                "scanned PDF has no text layer; OCR needs Windows 10/11 and "
                "the 'extract' extra: pip install 'mdrack[extract]'"
            )
    if need_ocr:
        from .ocr import ocr_available, ocr_png, render_pdf_pages

        if ocr_available():
            rendered = render_pdf_pages(path)
            for index in need_ocr:
                if index < len(rendered):
                    try:
                        texts[index] = ocr_png(rendered[index])
                    except Exception:  # noqa: BLE001 — keep other pages
                        texts[index] = ""

    blocks = [
        f"## Страница {number}\n\n{text}"
        for number, text in enumerate(texts, 1)
        if text
    ]
    if not blocks:
        raise RuntimeError("no text extracted from PDF (OCR failed or unavailable)")
    return "\n\n".join(blocks)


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


def _format_value(value: object) -> str:
    from datetime import date, datetime, time

    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _extract_xlsx(path: Path) -> str:
    try:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "XLSX support requires the 'extract' extra: pip install 'mdrack[extract]'"
        ) from exc

    values_wb = load_workbook(str(path), data_only=True, read_only=True)
    formulas_wb = load_workbook(str(path), data_only=False, read_only=True)
    lines: list[str] = []
    for sheet, values_sheet in zip(formulas_wb.worksheets, values_wb.worksheets):
        lines.append(f"## Лист: {sheet.title}")
        lines.append("")
        max_col = min(sheet.max_column or 0, 30)
        if max_col == 0:
            lines.append("(пусто)")
            lines.append("")
            continue
        header = ["", *[get_column_letter(i) for i in range(1, max_col + 1)]]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * (max_col + 1))
        for row_number, row in enumerate(sheet.iter_rows(), start=1):
            cells: list[str] = []
            for cell in row[:max_col]:
                value = cell.value
                if value is None:
                    cells.append("")
                    continue
                if getattr(cell, "data_type", None) == "f":
                    cached = values_sheet[cell.coordinate].value
                    cells.append(_format_value(cached) if cached is not None else f"={value}")
                else:
                    cells.append(_format_value(value))
            if not any(cells):
                continue
            lines.append(
                f"| {row_number} | " + " | ".join(_escape_cell(c) for c in cells) + " |"
            )
        lines.append("")
    return "\n".join(lines).strip()


def _extract_pptx(path: Path) -> str:
    try:
        from pptx import Presentation
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "PPTX support requires the 'extract' extra: pip install 'mdrack[extract]'"
        ) from exc

    presentation = Presentation(str(path))
    lines: list[str] = []
    for number, slide in enumerate(presentation.slides, start=1):
        lines.append(f"## Слайд {number}")
        lines.append("")
        for shape in slide.shapes:
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    lines.append(
                        "| " + " | ".join(_escape_cell(cell.text) for cell in row.cells) + " |"
                    )
                lines.append("")
            elif getattr(shape, "has_text_frame", False):
                text = shape.text_frame.text.strip()
                if text:
                    lines.append(text)
                    lines.append("")
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Заметки: {notes}")
                lines.append("")
    return "\n".join(lines).strip()


def _extract_csv(path: Path) -> str:
    import csv
    import io

    data = path.read_bytes()
    text = ""
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("utf-8", errors="replace")

    try:
        dialect = csv.Sniffer().sniff(text[:4096])
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    lines = ["## CSV"]
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue
        lines.append("| " + " | ".join(_escape_cell(cell) for cell in row) + " |")
    return "\n".join(lines).strip()
