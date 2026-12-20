"""Optional OCR (Windows.Media.Ocr) for scanned PDF pages.

No external binaries: uses the OCR engine built into Windows 10/11.
PDF pages are rendered with pypdfium2 and recognized as PNG images.
"""

from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path


def ocr_available() -> bool:
    """True when the Windows OCR API can be imported."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import winrt.windows.media.ocr  # noqa: F401
    except Exception:  # noqa: BLE001 — optional dependency
        return False
    return True


def render_pdf_pages(path: Path, scale: float = 2.0) -> list[bytes]:
    """Render every PDF page to PNG bytes (scale 2.0 ≈ 144 dpi)."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "OCR rendering requires the 'extract' extra: pip install 'mdrack[extract]'"
        ) from exc

    document = pdfium.PdfDocument(str(path))
    pages: list[bytes] = []
    try:
        for index in range(len(document)):
            page = document[index]
            try:
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil()
                    try:
                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        pages.append(buffer.getvalue())
                    finally:
                        image.close()
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        document.close()
    return pages


async def _ocr_png(data: bytes) -> str:
    from winrt.windows.graphics.imaging import BitmapDecoder
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

    stream = InMemoryRandomAccessStream()
    writer = DataWriter(stream)
    writer.write_bytes(data)
    await writer.store_async()
    stream.seek(0)

    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()

    languages = list(OcrEngine.available_recognizer_languages)
    engine = None
    for preferred in ("ru", "en-US", "en"):
        for language in languages:
            if language.language_tag.lower().startswith(preferred.lower()):
                engine = OcrEngine.try_create_from_language(language)
                if engine is not None:
                    break
        if engine is not None:
            break
    if engine is None:
        engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise RuntimeError("Windows OCR: no recognizer language is installed")

    result = await engine.recognize_async(bitmap)
    return "\n".join(line.text for line in result.lines).strip()


def ocr_png(data: bytes) -> str:
    """Recognize text on a PNG image using Windows OCR."""
    return asyncio.run(_ocr_png(data))


def ocr_pdf_pages(path: Path, scale: float = 2.0) -> list[str]:
    """Render and OCR every PDF page; returns one text per page."""
    return [ocr_png(png) for png in render_pdf_pages(path, scale=scale)]
