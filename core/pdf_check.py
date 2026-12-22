"""
Checks a downloaded judgment PDF and extracts its text. Shared by the HC and SC
producers, so both treat broken, encrypted and scanned files the same way.
"""

import io
import logging
import re

from pypdf import PdfReader

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 50    # less extracted text than this means a scanned page


def inspect_pdf(data: bytes) -> tuple[str, str]:
    """Check downloaded bytes and extract their text. Returns (problem, text).

    problem is "" when the document is usable, otherwise:
      bad_format      not a PDF at all (an error page, an empty body)
      truncated_pdf   the end of the file is missing
      encrypted_pdf / unreadable_pdf / needs_ocr
                      a complete PDF that no text can be read from
    """
    if b"%PDF-" not in data[:1024]:
        return "bad_format", ""
    if b"%%EOF" not in data:
        return "truncated_pdf", ""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            return "encrypted_pdf", ""
        pages = list(reader.pages)
        parts = []
        for page in pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception as e:  # one bad page must not lose the others
                log.debug("  text extraction failed on a page: %s", e)
    except Exception as e:
        log.debug("  PDF could not be opened: %s", e)
        return ("unreadable_pdf" if b"%%EOF" in data[-2048:] else "truncated_pdf"), ""

    text = "\n\n".join(p for p in parts if p)
    # lone surrogates and NULs from broken fonts cannot be stored as UTF-8 JSON
    text = text.encode("utf-8", "ignore").decode("utf-8").replace("\x00", "")
    if len(text.strip()) < MIN_TEXT_CHARS:
        return "needs_ocr", ""
    return "", text


_COMMON_WORDS = frozenset(
    "the of and in to is for that on by with this order court petitioner respondent".split())
MIN_COMMON_WORDS = 0.08   # share of all words: normal judgments 0.09 to 0.35, broken fonts below 0.07
MIN_INDIC_CHARS = 0.2


def looks_garbled(text: str) -> bool:
    """True when the text is symbols, or an Indian language in a pre-Unicode font.

    Some PDFs (most of Punjab & Haryana, some of Rajasthan) display correctly but
    yield text such as `!"#$%&'`. Only OCR can read those. Text that really is in
    an Indian script is not garbled.
    """
    words = text.lower().split()
    common = sum(w.strip(".,") in _COMMON_WORDS for w in words)
    if common >= MIN_COMMON_WORDS * len(words):
        return False
    indic = len(re.findall(r"[\u0900-\u0dff]", text))
    return indic < MIN_INDIC_CHARS * len("".join(words))


def read_pdf_fast(data: bytes) -> tuple[str, str]:
    """inspect_pdf with PyMuPDF: 4 to 17 times faster, and it does not split words
    into letters as pypdf does on many Bombay PDFs. Also reports "garbled_text".
    """
    import fitz

    if b"%PDF-" not in data[:1024]:
        return "bad_format", ""
    fitz.TOOLS.mupdf_display_errors(False)
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                return "encrypted_pdf", ""
            text = "\n\n".join(t for t in (page.get_text() for page in doc) if t.strip())
    except Exception as e:
        log.debug("  PDF could not be read: %s", e)
        return ("unreadable_pdf" if b"%%EOF" in data[-2048:] else "truncated_pdf"), ""
    text = text.encode("utf-8", "ignore").decode("utf-8").replace("\x00", "")
    if len(text.strip()) < MIN_TEXT_CHARS:
        return "needs_ocr", ""
    if looks_garbled(text):
        return "garbled_text", ""
    return "", text
