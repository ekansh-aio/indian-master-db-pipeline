"""
Walks an indiacode listing and keeps account of what it could not get.

Shared by the Central and State Acts scrapers. Output folder:
  metadata.jsonl       one line per act, only ever appended to
  {act name}.pdf       see PdfNames
  scrape_status.json   whether the last walk was complete, and every page, act and PDF
                       it is missing. Written as incomplete first, so a crash shows too.

Running a scrape again fills the gaps: acts already in metadata.jsonl are not fetched
again, but the listing is walked, so new acts and missing PDFs are picked up.
"""
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Callable, Collection, Dict, List
from urllib.parse import urlparse

log = logging.getLogger(__name__)

PAGE_SIZE = 100           # the most the India Code API gives
PAGE_TRIES = 3            # per listing page; each failure already waits in _get()
MAX_BAD_PAGES = 3         # failed or empty pages in a row before the walk ends
STATUS_FILE = "scrape_status.json"


class NeedsReview(Exception):
    """It is unclear whether we already have the act. A person has to decide."""


def handle_of(act_url: str) -> str:
    return urlparse(act_url).path.lstrip("/").removeprefix("handle/")


def load_metadata(path: Path) -> List[Dict]:
    """The acts in a metadata.jsonl. A line cut short by a crash is skipped."""
    if not path.exists():
        return []
    metas = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                meta = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(meta, dict) and meta.get("handle_id"):
                metas.append(meta)
    return metas


class PdfNames:
    """The PDF file name of each act, in metadata.jsonl order.

    Named after the act. When two acts share a name, the later one gets its ID added:
    otherwise the second would silently be given the first one's PDF.
    """

    def __init__(self):
        self._owner: Dict[str, str] = {}

    def name(self, meta: Dict) -> str:
        base = re.sub(r'[<>:"/\\|?*]', "_", meta.get("act_name") or "Unknown")
        base = re.sub(r"\s+", " ", base).strip()[:200]
        handle = meta.get("handle_id", "")
        if self._owner.setdefault(base.lower(), handle) != handle:
            base = f"{base[:150]} ({handle.replace('/', '_')})"
        return base + ".pdf"


def save_pdf(resp, dest: Path) -> None:
    """Write a download under a temporary name first, so a crash leaves no half PDF."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with part.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
        with part.open("rb") as f:
            if b"%PDF-" not in f.read(1024):
                raise ValueError("the answer is not a PDF")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def have_pdf(dest: Path) -> bool:
    return dest.exists() and dest.stat().st_size > 1024


def _write_status(out_dir: Path, status: Dict) -> None:
    tmp = out_dir / (STATUS_FILE + ".tmp")
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_dir / STATUS_FILE)


def walk_acts(
    out_dir: Path,
    list_page: Callable,      # offset -> (act URLs, has_next), or None if it failed
    act_page: Callable,       # URL -> metadata, or None if it failed
    fetch_pdf: Callable,      # (PDF URL, destination) -> bool
    *,
    metadata_only: bool = False,
    start_offset: int = 0,
    page_delay: float = 12,
    act_delay: float = 2,
    pdf_delay: float = 6,
    expected: Callable = lambda: None,   # -> how many acts the listing says it has
    no_pdf: Collection[str] = (),        # handles of acts whose PDF is not needed
) -> Dict:
    """Walk the listing to its end. Returns the status, also saved as STATUS_FILE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"
    names = PdfNames()
    known: Dict[str, tuple] = {}
    for meta in load_metadata(metadata_path):
        known.setdefault(meta["handle_id"], (meta, names.name(meta)))
    if known:
        log.info("Resuming: %d acts already in metadata.jsonl", len(known))
    if metadata_path.exists() and metadata_path.stat().st_size \
            and not metadata_path.read_bytes().endswith(b"\n"):
        with metadata_path.open("a", encoding="utf-8") as f:
            f.write("\n")    # a crash cut the last line short: keep the next one whole

    status = {"complete": False, "listed": 0, "new_acts": 0, "new_pdfs": 0,
              "failed_pages": [], "failed_acts": [], "failed_pdfs": [],
              "needs_review": [],
              "note": "the scrape has not finished",
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "finished_at": ""}
    _write_status(out_dir, status)
    status["note"] = ""

    listed: set = set()
    offset, bad_pages = start_offset, 0
    while True:
        page = None
        for _ in range(PAGE_TRIES):
            page = list_page(offset)
            if page is not None:
                break
        if page is None:
            log.error("List page offset=%d could not be read: up to %d acts not seen",
                      offset, PAGE_SIZE)
            status["failed_pages"].append(offset)
            urls, has_next = [], True
        else:
            urls, has_next = page

        if not urls:
            bad_pages += 1
            if not has_next:
                break
            if bad_pages >= MAX_BAD_PAGES:
                status["note"] = f"gave up at offset {offset}; later pages not seen"
                break
            offset += PAGE_SIZE
            time.sleep(page_delay)
            continue
        bad_pages = 0

        for url in urls:
            handle = handle_of(url)
            if handle in listed:
                continue
            listed.add(handle)
            if handle not in known:
                try:
                    meta = act_page(url)
                except NeedsReview as e:
                    log.error("Not saved, check by hand: %s %s", url, e)
                    status["needs_review"].append({"url": url, "why": str(e)})
                    continue
                time.sleep(act_delay)
                if meta is None:
                    log.error("Act page could not be read: %s", url)
                    status["failed_acts"].append(url)
                    continue
                with metadata_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(meta, ensure_ascii=False) + "\n")
                known[handle] = (meta, names.name(meta))
                status["new_acts"] += 1
                log.info("[%d] %s  year=%s  pdf=%s", status["new_acts"],
                         meta["act_name"][:70], meta.get("year") or "?",
                         "yes" if meta.get("pdf_url") else "no")
            meta, pdf_name = known[handle]
            if (metadata_only or handle in no_pdf or not meta.get("pdf_url")
                    or have_pdf(out_dir / pdf_name)):
                continue
            if fetch_pdf(meta["pdf_url"], out_dir / pdf_name):
                status["new_pdfs"] += 1
            else:
                status["failed_pdfs"].append(meta["pdf_url"])
            time.sleep(pdf_delay)

        if not has_next:
            break
        offset += PAGE_SIZE
        time.sleep(page_delay)

    status["listed"] = len(listed)
    if not listed:
        status["note"] = "the listing showed no acts at all: the site is down or has changed"
    elif start_offset and not status["note"]:
        status["note"] = f"started at offset {start_offset}, not at the beginning"
    elif not status["note"] and expected() is not None and len(listed) < expected():
        status["note"] = f"the listing has {expected()} acts, but only {len(listed)} were seen"
    status["complete"] = not (status["failed_pages"] or status["failed_acts"]
                              or status["failed_pdfs"] or status["needs_review"]
                              or status["note"])
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_status(out_dir, status)
    log.info("Listed=%d  new acts=%d  new PDFs=%d", status["listed"], status["new_acts"],
             status["new_pdfs"])
    if not status["complete"]:
        log.error("INCOMPLETE: %d list page(s), %d act(s) and %d PDF(s) missing, "
                  "%d act(s) to check by hand. %s "
                  "Details in %s; run the scrape again to fetch them.",
                  len(status["failed_pages"]), len(status["failed_acts"]),
                  len(status["failed_pdfs"]), len(status["needs_review"]), status["note"],
                  out_dir / STATUS_FILE)
    return status


def fetch_missing_pdfs(out_dir: Path, fetch_pdf: Callable, pdf_delay: float = 6) -> int:
    """Download the PDFs of acts already in metadata.jsonl. Returns how many failed."""
    names, failed, done = PdfNames(), 0, 0
    for meta in load_metadata(out_dir / "metadata.jsonl"):
        dest = out_dir / names.name(meta)
        if not meta.get("pdf_url") or have_pdf(dest):
            continue
        if fetch_pdf(meta["pdf_url"], dest):
            done += 1
        else:
            failed += 1
        time.sleep(pdf_delay)
    log.info("PDFs: downloaded=%d  failed=%d", done, failed)
    return failed
