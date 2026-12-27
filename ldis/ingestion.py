"""Load text from .txt / .md / .pdf / .docx files or uploaded bytes (English or Arabic)."""
from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from pathlib import Path

from .lang import detect_language
from .models import Document
from .ocr import IMAGE_TYPES, ocr_image_bytes, ocr_pdf_pages

SUPPORTED = {".txt", ".md", ".pdf", ".docx"} | IMAGE_TYPES
OCR_WARNING = ("Text was read by OCR and may contain mistakes. Check names, numbers and dates "
               "against the original document.")


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u200f", "").replace("\u200e", "").replace("\u202b", "").replace("\u202c", "")  # bidi marks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_doc_id(name: str, text: str) -> str:
    return hashlib.sha1(f"{name}\n{text[:5000]}".encode("utf-8")).hexdigest()[:10]


# --------------------------------------------------------------------------- #
# Arabic PDF clean-up (best effort)
# --------------------------------------------------------------------------- #
_AR_WORD = re.compile(r"[\u0621-\u064A]+")
_SWAP = str.maketrans("()[]{}<>", ")(][}{><")


def looks_reversed(text: str) -> bool:
    """Visual-order Arabic extracted from PDFs has 'ال' turned into 'لا' at word ends."""
    words = [w for w in _AR_WORD.findall(text) if len(w) > 3]
    starts = sum(1 for w in words if w.startswith("ال"))
    ends = sum(1 for w in words if w.endswith("لا"))
    return ends >= 4 and ends > 2 * starts


def unreverse_line(line: str) -> str:
    rev = line[::-1].translate(_SWAP)
    return re.sub(r"[A-Za-z0-9][A-Za-z0-9.,/%:@_\-]*", lambda m: m.group()[::-1], rev)


def fix_arabic_pdf_text(text: str) -> tuple[str, list[str]]:
    """NFKC folds Arabic presentation forms (ﻻ ﻷ ...) back to base letters; visual-order lines are reversed."""
    warnings: list[str] = []
    text = unicodedata.normalize("NFKC", text)
    if looks_reversed(text):
        text = "\n".join(unreverse_line(l) for l in text.split("\n"))
        warnings.append("The PDF stored Arabic in visual order; lines were reversed automatically (best effort). "
                        "Check the extracted text, or upload a DOCX/TXT for reliable results.")
    return text, warnings


def _read_pdf(data: bytes, warnings: list[str]) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "") for p in reader.pages]
    # pages with (almost) no text layer are scans: read them with OCR, keep real text elsewhere
    scanned = [i for i, t in enumerate(pages) if len(t.strip()) < 20]
    if scanned:
        try:
            for i, text in ocr_pdf_pages(data, scanned).items():
                pages[i] = text
            warnings.append(OCR_WARNING)
        except ValueError as exc:
            if len("".join(pages).strip()) < 20:  # nothing readable at all
                raise
            warnings.append(f"{len(scanned)} page(s) without text were skipped: {exc}")
    text = "\n".join(pages)
    if len(text.strip()) < 20:
        raise ValueError("No readable text found in this PDF, even with OCR.")
    return text


def _read_docx(data: bytes) -> str:
    import docx

    d = docx.Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def extract_text(name: str, data: bytes, warnings: list[str] | None = None) -> str:
    warnings = [] if warnings is None else warnings
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        return _read_pdf(data, warnings)
    if ext in IMAGE_TYPES:
        warnings.append(OCR_WARNING)
        return ocr_image_bytes(data)
    if ext == ".docx":
        return _read_docx(data)
    if ext in {".txt", ".md", ""}:
        # cp1256 = legacy Windows Arabic; tried before latin-1 (which never fails)
        for enc in ("utf-8", "utf-8-sig", "utf-16", "cp1256", "latin-1"):
            try:
                text = data.decode(enc)
            except UnicodeDecodeError:
                continue
            if enc == "utf-16" and not data[:2] in (b"\xff\xfe", b"\xfe\xff"):
                continue  # utf-16 without BOM is almost never intended
            return text
    raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")


def _build(name: str, raw: str, from_pdf: bool = False, warnings: list[str] | None = None) -> Document:
    warnings = list(warnings or [])
    lang = detect_language(raw)
    if lang == "ar" and from_pdf:
        raw, extra = fix_arabic_pdf_text(raw)
        warnings += extra
    text = normalize(raw)
    if not text:
        raise ValueError("The document is empty.")
    return Document(doc_id=make_doc_id(name, text), name=name, text=text, language=detect_language(text), warnings=warnings)


def load_bytes(name: str, data: bytes) -> Document:
    warnings: list[str] = []
    raw = extract_text(name, data, warnings)
    return _build(name, raw, from_pdf=Path(name).suffix.lower() == ".pdf", warnings=warnings)


def load_text(name: str, text: str) -> Document:
    return _build(name, text)


def load_document(path: str | Path) -> Document:
    p = Path(path)
    return load_bytes(p.name, p.read_bytes())
