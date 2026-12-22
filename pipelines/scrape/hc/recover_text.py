#!/usr/bin/env python3
"""
HC India — recover missing text: ADLS pdf/ → ADLS app/

Some High Court PDFs are stored without their app/ text document, or with one
whose text is empty, so Stage B never indexes them. This reads those PDFs from
ADLS, extracts the text and writes the documents. It never contacts the eCourts
portal.

  - Without --write it is a trial: it reads and extracts, and stores nothing.
  - Existing app/ documents are overwritten only when they have no text; their
    other fields are kept. Documents under DOC_CHECK_BYTES are opened to find
    those (with text they are rarely that small).
  - A stored "PDF" that is a portal error page is listed as error_page. Only the
    scraper can fetch the real one: see the command printed at the end.
  - What is left to do is worked out from storage each time, so a stopped or
    crashed run continues where it was when started again.
  - PDFs with no usable text (scans, broken fonts) are not written. They are
    listed in pipeline_progress/hc_text_recovery.db for OCR later.
  - The exit code is 1 while recoverable documents are still missing.

The PDF does not say reliably who the parties and judge are, so title and judge
are left empty rather than guessed. CNR and decision date come from the file name.

Do not run it together with the scraper or Stage B on the same year: all of them
update that year's _inventory.json.

Usage:
  python pipelines/scrape/hc/recover_text.py --status --years 2018 2024
  python pipelines/scrape/hc/recover_text.py --years 2024 --court 9_13 --limit 50
  python pipelines/scrape/hc/recover_text.py --years 2024 --court 9_13 --write
"""

import argparse
import json
import logging
import multiprocessing
import os
import queue
import re
import signal
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

from core.inventory import INVENTORY_FILENAME, merge_inventory_fs, read_inventory
from core.pdf_check import read_pdf_fast
from pipelines.scrape.hc.tracker import acquire_run_lock

log = logging.getLogger("hc.recover")

PDF_ROOT = "pdf/High_Court_Judgements"
APP_ROOT = "app/High_Court_Judgements"
DB_PATH = _ROOT / "pipeline_progress" / "hc_text_recovery.db"
COURT_CODES = Path(__file__).parent / "assets" / "court-codes.json"

BATCH = 1000              # documents between progress lines
EXTRACT_TIMEOUT = 60      # seconds; a normal PDF takes about 0.02
MAX_FAIL_STREAK = 50      # consecutive storage errors before the run stops
DOC_CHECK_BYTES = 4096    # docs without text measured 2.6 KB, with text from 3.1 KB
TEXT_FIELDS = ("full_text", "judgment_text", "text")   # as Stage B reads them

# Trying again cannot help with these: the PDF itself is the problem.
PERMANENT = {"needs_ocr", "garbled_text", "encrypted_pdf", "unreadable_pdf",
             "error_page", "truncated_pdf"}


class StorageDown(RuntimeError):
    """Too many storage errors in a row: carrying on would achieve nothing."""


# ── Documents that cannot be recovered ─────────────────────────────────────────

class Problems:
    """SQLite list of the PDFs that gave no document, and why."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS problems (path TEXT PRIMARY KEY, year INTEGER,"
            " court TEXT, reason TEXT, detail TEXT, recorded_at TEXT)")

    def permanent(self, year: int, court: str) -> dict:
        rows = self._conn.execute(
            "SELECT path, reason FROM problems WHERE year=? AND court=?", (year, court))
        return {path: reason for path, reason in rows if reason in PERMANENT}

    def save(self, year: int, court: str, results: list) -> None:
        """results: [(path, reason, detail)]; an empty reason clears the entry."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.executemany("DELETE FROM problems WHERE path=?",
                                   [(p,) for p, reason, _ in results if not reason])
            self._conn.executemany(
                "INSERT OR REPLACE INTO problems VALUES (?,?,?,?,?,?)",
                [(p, year, court, reason, detail[:300], now)
                 for p, reason, detail in results if reason])

    def close(self) -> None:
        self._conn.close()


# ── Text extraction in separate processes ──────────────────────────────────────

def _exit_with_parent() -> None:
    multiprocessing.parent_process().join()
    os._exit(1)


def _init_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # the parent handles Ctrl-C
    # A killed run must not leave its workers behind.
    threading.Thread(target=_exit_with_parent, daemon=True).start()


class Extractor:
    """Runs func(data) in worker processes, so that a PDF which hangs or crashes
    the reader costs one document and not the run."""

    def __init__(self, workers: int, func=read_pdf_fast, timeout: float = EXTRACT_TIMEOUT):
        self._func, self._timeout = func, timeout
        self._pools: queue.Queue = queue.Queue()
        for _ in range(workers):
            self._pools.put(self._new())

    @staticmethod
    def _new():
        return multiprocessing.get_context("spawn").Pool(1, initializer=_init_worker)

    def __call__(self, data: bytes) -> tuple:
        pool = self._pools.get()
        try:
            return pool.apply_async(self._func, (data,)).get(self._timeout)
        except multiprocessing.TimeoutError:
            pool.terminate()
            pool = self._new()
            return "unreadable_pdf", ""
        finally:
            self._pools.put(pool)

    def close(self) -> None:
        while not self._pools.empty():
            self._pools.get().terminate()


# ── Storage ────────────────────────────────────────────────────────────────────

def _list(fs, root: str, suffix: str) -> tuple[dict, set, dict]:
    """({file stem: path below root}, {paths of empty files}, {stem: size})."""
    found, empty, sizes = {}, set(), {}
    try:
        for item in fs.get_paths(path=root, recursive=True):
            name = item.name.rsplit("/", 1)[-1]
            if item.is_directory or not name.endswith(suffix) or name.startswith("_"):
                continue
            if item.content_length == 0:   # an interrupted upload
                empty.add(item.name)
                continue
            found[name[:-len(suffix)]] = item.name[len(root) + 1:]
            sizes[name[:-len(suffix)]] = item.content_length or 0
    except ResourceNotFoundError:
        pass
    return found, empty, sizes


def _text_of(doc) -> str:
    return next((doc[f] for f in TEXT_FIELDS
                 if isinstance(doc, dict) and isinstance(doc.get(f), str) and doc[f].strip()), "")


def _without_text(fs, path: str):
    """The stored doc at path if its text is empty, else None. Raises on read errors."""
    data = fs.get_file_client(path).download_file().readall()
    try:
        doc = json.loads(data)
    except ValueError:
        return None          # not a doc this tool understands: left alone
    if not isinstance(doc, dict) or _text_of(doc):
        return None
    return doc


def _courts(fs, year: int) -> list[str]:
    try:
        return sorted(p.name.rsplit("court=", 1)[1]
                      for p in fs.get_paths(path=f"{PDF_ROOT}/year={year}", recursive=False)
                      if p.is_directory and "court=" in p.name)
    except ResourceNotFoundError:
        return []


def survey(fs, year: int, court: str, workers: int = 16) -> dict:
    """What is stored for one court and year, and which PDFs have no usable doc.

    no_text maps the full path of each stored doc without text to its content,
    so its other fields can be kept when the text is added.
    """
    tail = f"year={year}/court={court}"
    with ThreadPoolExecutor(2) as ex:
        pdf_f = ex.submit(_list, fs, f"{PDF_ROOT}/{tail}", ".pdf")
        app_f = ex.submit(_list, fs, f"{APP_ROOT}/{tail}", ".json")
        (pdfs, _, _), (docs, empty_docs, sizes) = pdf_f.result(), app_f.result()
    small = [stem for stem in docs if stem in pdfs and sizes[stem] < DOC_CHECK_BYTES]
    paths = [f"{APP_ROOT}/{tail}/{docs[stem]}" for stem in small]
    with ThreadPoolExecutor(workers) as ex:
        found = list(ex.map(lambda path: _without_text(fs, path), paths))
    no_text = {path: doc for path, doc in zip(paths, found) if doc is not None}
    blank = {stem for stem, path in zip(small, paths) if path in no_text}
    return {
        "pdfs": len(pdfs),
        "docs": {f"court={court}/{rel}" for rel in docs.values()},
        "empty_docs": empty_docs,
        "no_text": no_text,
        "missing": sorted(f"{tail}/{rel}" for stem, rel in pdfs.items()
                          if stem not in docs or stem in blank),
    }


# ── One document ───────────────────────────────────────────────────────────────

def _app_path(pdf_path: str) -> str:
    return pdf_path[:-len(".pdf")] + ".json"


def build_doc(rel_path: str, text: str, court_names: dict) -> dict:
    """The app/ document of year=Y/court=C/bench=B/{stem}.pdf.

    Same fields as downloader._build_app_doc; what a PDF cannot tell is empty.
    """
    parts = dict(p.split("=", 1) for p in rel_path.split("/") if "=" in p)
    stem = rel_path.rsplit("/", 1)[-1][:-len(".pdf")]
    court = parts["court"]
    code = court.replace("_", "~")
    name = court_names.get(code, "")
    # APHC010017862018_1_2021-12-23, or in Calcutta WBCHCA0000011976_1_2025-11-03
    m = re.match(r"([A-Z]{4}[A-Z0-9]{2}\d{10})_", stem)
    cnr = m.group(1) if m else ""
    m = re.search(r"_(\d{4})-(\d{2})-(\d{2})$", stem)
    decided = f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else None
    details = {
        "court_name": name, "title": "", "judge": "", "cnr": cnr,
        "date_of_registration": "", "decision_date": decided, "disposal_nature": "",
    }
    return {
        "doc_id": stem,
        "doc_name": f"{stem}.pdf",
        "year": parts["year"],
        "court": court,
        "bench": parts.get("bench", ""),
        "judgment_text": text,
        **details,
        "metadata": {"court_code": code, "court": name, **details},
    }


def recover_one(fs, rel_path: str, extract, court_names: dict, write: bool,
                replace: bool = False, existing=None) -> tuple[str, str, str]:
    """Returns (path, reason, detail); reason is "" when the document is complete.

    existing: the stored doc without text, whose fields are kept (implies replace).
    """
    try:
        data = fs.get_file_client(f"{PDF_ROOT}/{rel_path}").download_file().readall()
    except Exception as e:
        return rel_path, "read_fail", str(e)
    try:
        problem, text = extract(data)
    except Exception as e:
        return rel_path, "unreadable_pdf", str(e)
    if problem == "bad_format":
        problem = "error_page"        # the portal's error page, stored as the PDF
    if problem:
        return rel_path, problem, f"{len(data)} bytes"
    if write:
        doc = build_doc(rel_path, text, court_names)
        if existing:
            doc = {**existing, "judgment_text": text}
            for field in TEXT_FIELDS:   # an empty one would hide judgment_text
                if field != "judgment_text" and field in doc:
                    doc[field] = text
        try:
            fs.get_file_client(f"{APP_ROOT}/{_app_path(rel_path)}").upload_data(
                json.dumps(doc, ensure_ascii=False).encode("utf-8"),
                overwrite=replace or existing is not None)
        except ResourceExistsError:
            pass   # stored by someone else since the listing
        except Exception as e:
            return rel_path, "upload_fail", str(e)
    return rel_path, "", ""


# ── One court ──────────────────────────────────────────────────────────────────

def _spread(items: list, limit) -> list:
    """At most limit items, taken evenly from the whole list (so from every bench)."""
    if not limit or len(items) <= limit:
        return items
    return [items[i * len(items) // limit] for i in range(limit)]


def _update_inventory(fs, year: int, docs: set) -> bool:
    """Make sure the year's inventory, which is where Stage B looks, has docs.

    docs is everything stored for the court, so documents of an earlier run that
    was killed before it got here are added too.

    A missing inventory, or one with bare file names, is left alone: Stage B then
    lists storage itself and writes a complete one. Creating one here, with one
    court in it, would hide all the other courts.
    """
    root = f"{APP_ROOT}/year={year}"
    path = f"{root}/{INVENTORY_FILENAME}"
    try:
        known = read_inventory(fs, path)
    except Exception as e:
        log.error("  %s could not be read (%s); it was left unchanged", path, e)
        return False
    if not known or any("/" not in f for f in known) or docs <= set(known):
        return True
    return merge_inventory_fs(fs, path, docs, "hc", year, root) > 0


def recover_court(fs, year: int, court: str, extract, problems, court_names: dict,
                  write: bool = False, limit=None, workers: int = 16,
                  retry_problems: bool = False, stop=None) -> Counter:
    """Recover one court and year. Returns counts, "left" being those still to do."""
    stop = stop or threading.Event()
    log.info("year=%d court=%s: listing storage", year, court)
    found = survey(fs, year, court, workers)
    known_bad = {} if retry_problems else problems.permanent(year, court)
    todo = [p for p in found["missing"] if p not in known_bad]
    chosen = _spread(todo, limit)
    stats = Counter(pdfs=found["pdfs"], missing=len(found["missing"]),
                    known_problem=len(found["missing"]) - len(todo))
    stats["doc_without_text"] = len(found["no_text"])
    log.info("year=%d court=%s: %d PDFs, %d without text (%d of them have a doc with"
             " empty text), %d known problems, trying %d%s",
             year, court, stats["pdfs"], stats["missing"], len(found["no_text"]),
             stats["known_problem"], len(chosen), "" if write else " (trial, nothing is stored)")

    outcome = Counter()          # "recovered" or the reason it was not
    docs, streak, last_error = set(found["docs"]), 0, ""
    started = time.time()

    def work(path):
        if stop.is_set():
            return None
        app = f"{APP_ROOT}/{_app_path(path)}"
        return recover_one(fs, path, extract, court_names, write,
                           replace=app in found["empty_docs"],
                           existing=found["no_text"].get(app))

    try:
        with ThreadPoolExecutor(workers) as ex:
            for start in range(0, len(chosen), BATCH):
                if stop.is_set():
                    break
                results = []
                for result in ex.map(work, chosen[start:start + BATCH]):
                    if result is None:
                        continue
                    results.append(result)
                    path, reason, detail = result
                    outcome[reason or "recovered"] += 1
                    if not reason:
                        docs.add(_app_path(path.split("/", 1)[1]))
                    if reason in ("read_fail", "upload_fail"):
                        streak, last_error = streak + 1, detail
                        if streak >= MAX_FAIL_STREAK:
                            stop.set()
                    else:
                        streak = 0
                if write:
                    problems.save(year, court, results)
                done = sum(outcome.values())
                log.info("  %d/%d  %.0f docs/s  %s", done, len(chosen),
                         done / max(0.001, time.time() - started), dict(outcome))
    finally:
        if write and not _update_inventory(fs, year, docs):
            stats["inventory_fail"] = 1
    if streak >= MAX_FAIL_STREAK:
        raise StorageDown(f"{streak} storage errors in a row, last: {last_error}")
    settled = sum(n for key, n in outcome.items() if key == "recovered" or key in PERMANENT)
    stats.update(outcome)
    stats["left"] = len(todo) - (settled if write else 0)
    return stats


# ── Whole run ──────────────────────────────────────────────────────────────────

def show_status(fs, years: list, court, problems) -> int:
    """Print every court with missing text. Returns how many can still be recovered."""
    left = 0
    for year in years:
        courts = [court] if court else _courts(fs, year)
        with ThreadPoolExecutor(6) as ex:
            surveys = list(ex.map(lambda c: survey(fs, year, c), courts))
        total = Counter()
        for name, found in zip(courts, surveys):
            bad = problems.permanent(year, name)
            unusable = sum(p in bad for p in found["missing"])
            todo = len(found["missing"]) - unusable
            total.update(pdfs=found["pdfs"], todo=todo, unusable=unusable)
            if todo or unusable:
                log.info("  %d  %-6s  %8d PDFs  %8d still to recover  %7d need OCR or broken",
                         year, name, found["pdfs"], todo, unusable)
        log.info("%d  total   %8d PDFs  %8d still to recover  %7d need OCR or broken",
                 year, total["pdfs"], total["todo"], total["unusable"])
        left += total["todo"]
    return left


def run(fs, years: list, court, extract, problems, court_names: dict, stop=None,
        **options) -> int:
    """Returns the exit code: 0 only when nothing recoverable is left."""
    stop = stop or threading.Event()
    total, failed = Counter(), []
    for year in years:
        for name in ([court] if court else _courts(fs, year)):
            if stop.is_set():
                failed.append(f"{year}/{name}: not started")
                continue
            try:
                stats = recover_court(fs, year, name, extract, problems, court_names,
                                      stop=stop, **options)
            except Exception as e:   # one court must not hold up the others
                log.error("year=%d court=%s failed: %s", year, name, e)
                failed.append(f"{year}/{name}: {e}")
                continue             # StorageDown has set stop
            total.update(stats)
            if stats["inventory_fail"]:
                failed.append(f"{year}/{name}: inventory not updated, run again")
    log.info("=" * 60)
    log.info("Finished" if options.get("write") else "Trial finished, nothing was stored")
    for key, count in sorted(total.items()):
        log.info("  %-16s %d", key, count)
    for line in failed:
        log.error("  NOT COMPLETE  %s", line)
    if total["error_page"]:
        log.error("  %d stored PDFs are portal error pages. Fetch them again with the"
                  " scraper, per court and year:", total["error_page"])
        log.error("    python pipelines/scrape/hc/run.py --court <code> --start-date"
                  " <year>-01-01 --end-date <year>-12-31 --rescan --sync-index")
    return 1 if failed or total["left"] else 0


def _make_fs(pool_size: int):
    import requests
    from azure.core.pipeline.transport import RequestsTransport
    from azure.storage.filedatalake import DataLakeServiceClient
    account = os.getenv("ADLS_ACCOUNT_NAME", "")
    credential = os.getenv("ADLS_SAS_TOKEN") or os.getenv("ADLS_ACCOUNT_KEY")
    if not account or not credential:
        sys.exit("Set ADLS_ACCOUNT_NAME and ADLS_ACCOUNT_KEY (or ADLS_SAS_TOKEN) in .env")
    container = os.getenv("ADLS_CONTAINER_NAME") or os.getenv("ADLS_CONTAINER", "raw")
    # RequestsTransport itself keeps only 10 connections and has no setting for it.
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=pool_size))
    return DataLakeServiceClient(
        account_url=f"https://{account}.dfs.core.windows.net", credential=credential,
        transport=RequestsTransport(session=session, session_owner=False),
        connection_timeout=60, read_timeout=120,
    ).get_file_system_client(container)


def main() -> int:
    parser = argparse.ArgumentParser(description="Recover missing HC text from the PDFs in ADLS")
    parser.add_argument("--years", type=int, nargs="+", required=True,
                        help="one or more years; each is run as given, not as a range")
    parser.add_argument("--court", help="one court folder, e.g. 9_13 (default: all)")
    parser.add_argument("--write", action="store_true",
                        help="store the documents (default: trial run, nothing is stored)")
    parser.add_argument("--status", action="store_true", help="only show what is missing")
    parser.add_argument("--limit", type=int, help="at most this many documents per court")
    parser.add_argument("--workers", type=int, default=32, help="parallel downloads")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="processes extracting text")
    parser.add_argument("--retry-problems", action="store_true",
                        help="also try PDFs already recorded as unusable")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                        stream=sys.stdout, force=True)
    for noisy in ("azure", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    fs = _make_fs(args.workers + 4)
    problems = Problems(DB_PATH)
    if args.status:
        return 1 if show_status(fs, args.years, args.court, problems) else 0

    lock = acquire_run_lock(DB_PATH) if args.write else None
    stop = threading.Event()

    def on_sigint(sig, frame):
        if stop.is_set():
            os._exit(130)
        log.warning("Stopping after the documents in progress (Ctrl-C again to force)")
        stop.set()

    signal.signal(signal.SIGINT, on_sigint)
    court_names = json.loads(COURT_CODES.read_text(encoding="utf-8"))
    extract = Extractor(args.processes)
    try:
        return run(fs, args.years, args.court, extract, problems, court_names, stop=stop,
                   write=args.write, limit=args.limit, workers=args.workers,
                   retry_problems=args.retry_problems)
    finally:
        extract.close()
        problems.close()
        if lock:
            lock.close()


if __name__ == "__main__":
    sys.exit(main())
