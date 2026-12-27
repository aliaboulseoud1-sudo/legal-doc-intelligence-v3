"""OCR for scanned PDFs and images (Arabic + English) using Tesseract.

Needs the Tesseract program with the ``ara`` and ``eng`` language data, plus the Python
packages ``pytesseract``, ``pypdfium2`` and ``Pillow``. Set ``TESSERACT_CMD`` if the
program is not on PATH, and ``LDIS_OCR_MAX_PAGES`` to change the page limit (default 30).
"""
from __future__ import annotations

import io
import os
import re
import shutil
from pathlib import Path

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
LANGS = "ara+eng"
DPI = 200
MAX_SIDE = 2400  # pixels (about A4 at 200 dpi); larger pages / photos are scaled down, which reads Arabic better
INSTALL_HELP = (
    "OCR needs Tesseract with Arabic and English data. Windows: install it from "
    "https://github.com/UB-Mannheim/tesseract/wiki and tick 'Arabic' during setup. "
    "Linux: apt install tesseract-ocr tesseract-ocr-ara."
)


def max_pages() -> int:
    return int(os.environ.get("LDIS_OCR_MAX_PAGES", "30"))


def _find_tesseract() -> str | None:
    candidates = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"),
                  r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                  r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                  os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")]
    return next((c for c in candidates if c and Path(c).is_file()), None)


def _engine():
    try:
        import pytesseract
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise ValueError(f"OCR packages are missing ({exc.name}). Run: pip install -r requirements.txt") from exc
    cmd = _find_tesseract()
    if not cmd:
        raise ValueError(INSTALL_HELP)
    pytesseract.pytesseract.tesseract_cmd = cmd
    missing = {"ara", "eng"} - set(pytesseract.get_languages(config=""))
    if missing:
        raise ValueError(f"Tesseract is missing language data: {', '.join(sorted(missing))}. {INSTALL_HELP}")
    return pytesseract


def ocr_image(image) -> str:
    """OCR one PIL image."""
    from PIL import ImageOps

    tess = _engine()
    image = ImageOps.exif_transpose(image).convert("L")  # respect phone-camera rotation
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    elif max(image.size) < 1600:  # small scans read better when enlarged
        image = image.resize((image.width * 2, image.height * 2))
    text = tess.image_to_string(image, lang=LANGS, config="--psm 3")
    # Arabic-only pages are read noticeably better without the English model
    arabic = len(re.findall("[\u0621-\u064A]", text))
    latin = len(re.findall("[A-Za-z]", text))
    if arabic and latin < 0.1 * (arabic + latin):
        text = tess.image_to_string(image, lang="ara", config="--psm 3")
    return text


def ocr_image_bytes(data: bytes) -> str:
    try:
        from PIL import Image, ImageSequence
    except ImportError as exc:
        raise ValueError("OCR packages are missing. Run: pip install -r requirements.txt") from exc
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise ValueError("The image file could not be opened.") from exc
    frames = [f.copy() for f in ImageSequence.Iterator(image)]  # multi-page TIFF
    if len(frames) > max_pages():
        raise ValueError(f"Too many pages for OCR (limit {max_pages()}).")
    return "\n".join(ocr_image(f) for f in frames)


def ocr_pdf_pages(data: bytes, page_numbers: list[int]) -> dict[int, str]:
    """OCR the given (0-based) pages of a PDF."""
    if len(page_numbers) > max_pages():
        raise ValueError(f"This PDF has {len(page_numbers)} scanned pages; the OCR limit is {max_pages()}. "
                         "Split the file or set LDIS_OCR_MAX_PAGES.")
    _engine()  # fail early with a clear message
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ValueError("OCR packages are missing. Run: pip install -r requirements.txt") from exc
    pdf = pdfium.PdfDocument(data)
    out: dict[int, str] = {}
    try:
        for n in page_numbers:
            page = pdf[n]
            width, height = page.get_size()  # points
            scale = min(DPI / 72, MAX_SIDE / max(width, height))
            out[n] = ocr_image(page.render(scale=scale).to_pil())
    finally:
        pdf.close()
    return out
