"""
Checks a downloaded judgment PDF and extracts its text. Shared by the HC and SC
producers, so both treat broken, encrypted and scanned files the same way.
"""

import io
import logging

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
