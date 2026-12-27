import io

import pytest

from ldis import ocr
from ldis.ingestion import load_bytes

pytest.importorskip("pytesseract")
PIL = pytest.importorskip("PIL")

needs_tesseract = pytest.mark.skipif(ocr._find_tesseract() is None, reason="Tesseract is not installed")


def _page():
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (1700, 500), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=42)
    draw.text((80, 80), "1. Governing Law", fill=0, font=font)
    draw.text((80, 180), "This Agreement shall be governed by the laws of Egypt.", fill=0, font=font)
    return image


def _bytes(fmt):
    buf = io.BytesIO()
    _page().save(buf, format=fmt)
    return buf.getvalue()


@needs_tesseract
@pytest.mark.parametrize("name,fmt", [("scan.png", "PNG"), ("scan.pdf", "PDF")])
def test_scanned_input_is_read_with_ocr(name, fmt):
    doc = load_bytes(name, _bytes(fmt))
    assert "governed by the laws of Egypt" in doc.text
    assert any("OCR" in w for w in doc.warnings)


def test_clear_error_without_tesseract(monkeypatch):
    monkeypatch.setattr(ocr, "_find_tesseract", lambda: None)
    with pytest.raises(ValueError, match="Tesseract"):
        load_bytes("scan.png", _bytes("PNG"))
