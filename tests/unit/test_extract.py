"""Extraction tests for PDF/DOCX sources."""

from __future__ import annotations

from pathlib import Path

import pytest

from mdrack.extract import extract_text


def _make_pdf(path: Path, text: str = "Hello PDF") -> None:
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))


def test_extract_markdown(tmp_path: Path) -> None:
    path = tmp_path / "note.md"
    path.write_text("# Заголовок\n\nтекст", encoding="utf-8")
    assert extract_text(path) == "# Заголовок\n\nтекст"


def test_extract_pdf(tmp_path: Path) -> None:
    path = tmp_path / "doc.pdf"
    _make_pdf(path)
    text = extract_text(path)
    assert "Hello PDF" in text


def test_extract_docx(tmp_path: Path) -> None:
    from docx import Document

    path = tmp_path / "doc.docx"
    document = Document()
    document.add_heading("Заголовок", level=1)
    document.add_paragraph("Первый абзац")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "a"
    table.rows[0].cells[1].text = "b"
    document.save(path)

    text = extract_text(path)
    assert "# Заголовок" in text
    assert "Первый абзац" in text
    assert "| a | b |" in text


def test_extract_unsupported(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError, match="unsupported file type"):
        extract_text(path)


def test_extract_xlsx_keeps_cells_and_numbers(tmp_path: Path) -> None:
    from openpyxl import Workbook

    path = tmp_path / "table.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Данные"
    sheet["A1"] = "Поставщик"
    sheet["B1"] = "Сумма"
    sheet["A2"] = "ООО Ромашка"
    sheet["B2"] = 1234567.89
    workbook.save(path)

    text = extract_text(path)
    assert "## Лист: Данные" in text
    assert "| A | B |" in text
    assert "| 2 | ООО Ромашка | 1234567.89 |" in text


def test_extract_pptx_slides(tmp_path: Path) -> None:
    from pptx import Presentation
    from pptx.util import Inches

    path = tmp_path / "deck.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text_frame.text = "План работ"
    presentation.save(path)

    text = extract_text(path)
    assert "## Слайд 1" in text
    assert "План работ" in text


def test_extract_csv(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    text = extract_text(path)
    assert "| a | b |" in text
    assert "| 1 | 2 |" in text


def test_extract_scanned_pdf_with_ocr(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    from mdrack.ocr import ocr_available

    if not ocr_available():
        pytest.skip("Windows OCR is not available")
    font_path = Path(r"C:\Windows\Fonts\arial.ttf")
    if not font_path.is_file():
        pytest.skip("Arial font is not available")

    image = Image.new("RGB", (900, 240), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path), 56)
    draw.text((30, 80), "OCR TEST 123", font=font, fill="black")
    path = tmp_path / "scan.pdf"
    image.save(path, "PDF")

    text = extract_text(path)
    assert "ocr test 123" in text.lower()
    assert "## Страница 1" in text
