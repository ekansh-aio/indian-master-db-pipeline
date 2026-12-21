"""
SC ingest: any JudgmentSource -> ADLS pdf/ + app/

For each judgment the source lists:
  1. skip it if its app/ document already exists (never overwritten)
  2. use the PDF already in pdf/ if there is a good one, else source.fetch()
  3. check the PDF and extract its text (core/pdf_check.py)
  4. skip it if the same PDF is already stored under another name, unless the
     two have different CNRs (connected cases decided by one judgment)
  5. upload pdf/.../year=Y/{language}/{key}.pdf, then app/.../Y/{key}.json
The app/ document goes last: it is what marks a judgment as complete.

State is kept in a SQLite DB (the tables of pipelines/scrape/hc/tracker.py):
what is stored, what failed and why, and which date windows are finished.
"""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from core.adls_paths import get_app_root
from core.pdf_check import inspect_pdf
from pipelines.scrape.hc.pacer import PACER, PortalAbort
from pipelines.scrape.hc.storage_index import Dataset, StorageIndex
from pipelines.scrape.hc.tracker import (
    clear_failure, failure_statuses, file_insert, mark_window_done,
    paths_for_year, pending_failures, record_failure, window_settled,
)
from pipelines.scrape.sc.source import JudgmentSource, Record, SourceError, StopRun

log = logging.getLogger("sc.ingest")

PDF_ROOT = "pdf/Supreme_Court_Judgements"
APP_ROOT = get_app_root("sc")
PDF_DATASET = "SC_PDF"
APP_DATASET = "SC_APP"
COURT = "SC"                  # the one "court" in the tracker tables
COURT_NAME = "Supreme Court of India"
LANGUAGES = ("english", "regional")

SETTLE_DAYS = 30              # judgments can be published this long after their date
UPLOAD_RETRIES = 3
MAX_UPLOAD_STREAK = 5         # failed uploads in a row before giving up on storage
MAX_SEARCH_STREAK = 3         # failed windows in a row before giving up on the source
FLUSH_SECONDS = 300
BATCH_SIZE = 20               # PDFs fetched before the portal cooldown
BATCH_COOLDOWN = 300          # seconds; at least 5 minutes between fetch batches
CHUNK_SCRIPT = Path(__file__).resolve().parents[3] / "pipelines" / "process" / "sc.py"

_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,150}")
# Law report names, as in 2024_2_217_241: year, volume, first and last page.
# ADLS holds the English copies as 2024_2_217_241_EN.
_REPORT = re.compile(r"(?:S_)?\d{4}_\d+_\d+_\d+")
_REPORT_YEAR = re.compile(r"(\d{4})_\d+_\d+_\d+(?:_[A-Za-z]+)?")
_RESERVED = {
    "doc_id", "doc_name", "year", "title", "full_text", "judgment_text", "text",
    "court", "judge", "cnr", "decision_date", "disposal_nature", "pdf_link",
    "date", "jurisdiction", "original_source_path", "all_chunks_path",
}
_CONTENT_DDL = """
CREATE TABLE IF NOT EXISTS sc_pdfs (
    sha256 TEXT NOT NULL,
    path   TEXT NOT NULL,
    cnr    TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (sha256, path)
)"""


def _open_content(conn) -> None:
    """Which PDF is stored where. Imports the one-path-per-PDF table it replaces."""
    with conn:
        conn.execute(_CONTENT_DDL)
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='sc_content'").fetchone():
            conn.execute("INSERT OR IGNORE INTO sc_pdfs(sha256, path)"
                         " SELECT sha256, path FROM sc_content")
            conn.execute("DROP TABLE sc_content")


class StorageUnavailable(RuntimeError):
    """ADLS cannot be relied on, so carrying on would only waste downloads."""


class DocFailure(Exception):
    def __init__(self, reason: str, detail: str = "", permanent: bool = False):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail, self.permanent = reason, detail, permanent


# Errors that end the run instead of being counted against one judgment.
_FATAL = (NotImplementedError, StopRun, PortalAbort, StorageUnavailable)


def storage_index(conn) -> StorageIndex:
    return StorageIndex([
        Dataset(conn, PDF_DATASET, PDF_ROOT, ".pdf", "sc_pdfs",
                year_relative=False, needs_court=False),
        Dataset(conn, APP_DATASET, APP_ROOT, ".json", "sc_app",
                year_relative=True, year_dir="{year}", needs_court=False),
    ])


def record_problem(r: Record) -> str:
    """Why this record cannot be stored, or ""."""
    if not isinstance(r, Record):
        return f"not a Record: {type(r).__name__}"
    key = r.key if isinstance(r.key, str) else ""
    if (not _KEY.fullmatch(key) or key.lower().endswith((".pdf", ".json"))
            or "_done_" in key or "_all_chunks" in key):
        return f"unusable key {r.key!r} (letters, digits, _ . - and no extension)"
    if not isinstance(r.year, int) or not 1950 <= r.year <= date.today().year + 1:
        return f"{key}: unusable year {r.year!r}"
    if r.language not in LANGUAGES:
        return f"{key}: language must be one of {LANGUAGES}, not {r.language!r}"
    if not isinstance(r.extra, dict):
        return f"{key}: extra must be a dict"
    return ""


def _portal_date(value) -> str:
    """"YYYY-MM-DD" (or a date) as the DD-MM-YYYY the HC app/ documents use."""
    if not value:
        return ""
    try:
        parsed = value if isinstance(value, date) else datetime.strptime(
            str(value).strip(), "%Y-%m-%d")
    except ValueError:
        log.warning("  ignoring decision_date %r (expected YYYY-MM-DD)", value)
        return ""
    return parsed.strftime("%d-%m-%Y")


def build_app_doc(r: Record, text: str) -> dict:
    """The document Stage B (pipelines/process/sc.py) reads."""
    doc: dict = {
        "doc_id": r.key,
        "year": str(r.year),
        "title": str(r.title or r.key),
        "full_text": text,
        "doc_name": f"{r.key}.pdf",
        "court": COURT_NAME,
    }
    for name in ("judge", "cnr", "disposal_nature", "pdf_link"):
        if getattr(r, name):
            doc[name] = str(getattr(r, name))
    decided = _portal_date(r.decision_date)
    if decided:
        doc["decision_date"] = decided
    extra = {k: v for k, v in r.extra.items() if k not in _RESERVED}
    if extra:
        doc["metadata"] = extra
    return doc


class SCIngest:
    """One run over one source.

    uploader: callable(adls_path, bytes) -> error string, "" on success
    reader:   callable(adls_path) -> bytes, or None if the file does not exist
    """

    def __init__(self, source: JudgmentSource, conn, fs, uploader: Callable,
                 reader: Callable, *, dry_run: bool = False,
                 limit: Optional[int] = None, max_attempts: int = 3,
                 rescan: bool = False, english_only: bool = False,
                 stop_event: Optional[threading.Event] = None):
        self.source = source
        self.conn = conn
        self.fs = fs
        self.uploader = uploader
        self.reader = reader
        self.index = storage_index(conn)
        self.dry_run = dry_run
        self.limit = limit
        self.max_attempts = max_attempts
        self.rescan = rescan
        self.english_only = english_only
        self.stop = stop_event or threading.Event()
        self.stats: Counter = Counter()
        self._years: dict = {}      # year -> (pdf paths, app paths), by lower case
        self._seen: set = set()
        self._idents: set = set()   # tracker keys of every record listed so far
        self._span = None           # (from, to) being walked, as YYYY-MM-DD
        self._statuses: dict = {}
        self._completed = 0
        self._fetch_streak = 0
        self._upload_streak = 0
        self._last_call = None
        self._next_flush = time.monotonic() + FLUSH_SECONDS
        self._batch: list = []
        self._batch_size = BATCH_SIZE if getattr(source, "name", None) == "mine" else 0
        _open_content(conn)

    # ── the run ───────────────────────────────────────────────────────────────

    def run(self, windows: list) -> bool:
        """Walk the (from_date, to_date) windows. True if nothing is left to retry."""
        self._statuses = failure_statuses(self.conn, COURT)
        due = [f["decision_date"] for f in pending_failures(self.conn, COURT)]
        search_streak = 0
        try:
            for start, end in windows:
                if self.stop.is_set() or self._limit_reached():
                    break
                span = (start.isoformat(), end.isoformat())
                # A judgment awaiting a retry reopens its window.
                if (self.source.track_windows and not self.rescan
                        and not any(span[0] <= d <= span[1] for d in due)
                        and window_settled(self.conn, COURT, *span, SETTLE_DAYS)):
                    self.stats["windows_skipped"] += 1
                    continue
                log.info("  %s: %s to %s", self.source.name, *span)
                self._span = span
                try:
                    found, unfinished, complete = self._walk(start, end)
                except _FATAL:
                    raise
                except Exception as e:
                    if self.stop.is_set():
                        break
                    log.error("  search failed for %s to %s: %s", *span, e,
                              exc_info=not isinstance(e, SourceError))
                    self.stats["windows_failed"] += 1
                    search_streak += 1
                    if search_streak >= MAX_SEARCH_STREAK:
                        raise StopRun(f"{search_streak} searches in a row failed: {e}")
                    continue
                search_streak = 0
                # An empty answer is not proof of an empty window, so it is
                # searched again next run.
                if (complete and found and not unfinished and not self.dry_run
                        and self.source.track_windows):
                    mark_window_done(self.conn, COURT, *span)
                if (complete and found and not self.dry_run
                        and self.source.track_windows):
                    self._count_unlisted(*span)
        finally:
            if not self.dry_run:
                self.flush()
        return not (self.stats["failed_will_retry"] or self.stats["bad_records"]
                    or self.stats["windows_failed"]
                    or self.stats["inventories_failed"])

    def _count_unlisted(self, start: str, end: str) -> None:
        """Failures of a window just walked that it no longer lists: an attempt each."""
        for f in pending_failures(self.conn, COURT):
            if f["doc_key"] in self._idents or not start <= f["decision_date"] <= end:
                continue
            attempts, status = record_failure(
                self.conn, f["doc_key"], COURT, "", f["decision_date"], "not_returned",
                f"search no longer lists it (was {f['reason']})", "", False,
                self.max_attempts)
            self._statuses[f["doc_key"]] = status
            self.stats["failed_parked" if status == "dead" else "failed_will_retry"] += 1
            log.warning("  %s not returned by search (attempt %d, %s)",
                        f["doc_key"], attempts, status)

    def _walk(self, start: date, end: date) -> tuple:
        """(records found, records left unfinished, walked to the end)."""
        found = unfinished = 0
        self._wait()
        for record in self.source.search(start, end):
            if self.stop.is_set():
                self._flush_batch()
                return found, unfinished, False
            found += 1
            if not self._handle(record):
                unfinished += 1
            if self._upload_streak >= MAX_UPLOAD_STREAK:
                raise StorageUnavailable(f"{self._upload_streak} uploads in a row failed")
            streak = self.source.max_failures_in_a_row
            if streak and self._fetch_streak >= streak:
                raise StopRun(f"{self._fetch_streak} downloads in a row failed")
            if self._limit_reached():
                log.info("  --limit %d reached, stopping", self.limit)
                self._flush_batch()
                return found, unfinished, False
            if not self.dry_run and time.monotonic() >= self._next_flush:
                self.flush()
        self._flush_batch()
        return found, unfinished, not self.stop.is_set()

    def _limit_reached(self) -> bool:
        return bool(self.limit) and self._completed >= self.limit

    def flush(self) -> None:
        """Bring _inventory.json up to date, so Stage B sees the new documents."""
        self.stats["inventories_failed"] = self.index.flush_inventories(self.fs)
        self._next_flush = time.monotonic() + FLUSH_SECONDS

    def _wait(self) -> None:
        if self._last_call is not None:
            delay = self._last_call + self.source.min_interval - time.monotonic()
            if delay > 0:
                self.stop.wait(delay)
        self._last_call = time.monotonic()

    # ── one judgment ──────────────────────────────────────────────────────────

    def _handle(self, r: Record) -> bool:
        """Process one record. False if it still needs another run."""
        problem = record_problem(r)
        if problem:
            self.stats["bad_records"] += 1
            log.error("  bad record from the source: %s", problem)
            return False
        listed, r = r, self._as_stored(r)
        # English and regional copies share a key but fail separately.
        ident = f"{r.year}/{r.key}" + ("" if r.language == "english" else "/regional")
        self._idents.add(ident)
        seen = ident.lower()
        if seen in self._seen:
            self.stats["listed_twice"] += 1
            log.info("  listed twice, second one ignored: %s", ident)
            return True
        self._seen.add(seen)
        if self.english_only and r.language != "english":
            self.stats["regional_skipped"] += 1
            return True
        try:
            outcome = self._process(r, ident, listed)
        except _FATAL:
            raise
        except Exception as e:
            if self.stop.is_set():
                return False   # cut short by shutdown: not the judgment's fault
            return self._failed(r, ident, e)
        self._record_outcome(ident, outcome)
        return True

    def _record_outcome(self, ident: str, outcome: str) -> None:
        self.stats[outcome] += 1
        if outcome in ("stored", "stored_from_pdf", "stored_pdf_only", "would_store"):
            self._completed += 1
        if outcome != "parked" and ident in self._statuses and not self.dry_run:
            clear_failure(self.conn, ident)
            del self._statuses[ident]

    def _failed(self, r: Record, ident: str, error: Exception) -> bool:
        if isinstance(error, DocFailure):
            failure = error
        elif isinstance(error, SourceError):
            failure = DocFailure("fetch_error", str(error), error.permanent)
        else:
            log.error("  unexpected error on %s", ident, exc_info=error)
            failure = DocFailure("error", f"{type(error).__name__}: {error}")
        if failure.reason in ("fetch_error", "error", "bad_format", "truncated_pdf"):
            self._fetch_streak += 1
        if self.dry_run:
            return False
        # A date inside the window that listed it, so a retry searches there.
        decided = str(r.decision_date or "")
        if self._span and not self._span[0] <= decided <= self._span[1]:
            decided = self._span[0]
        attempts, status = record_failure(
            self.conn, ident, COURT, "",
            decided or f"{r.year}-01-01",
            failure.reason, failure.detail, "", failure.permanent, self.max_attempts)
        self._statuses[ident] = status
        parked = status == "dead"
        self.stats["failed_parked" if parked else "failed_will_retry"] += 1
        log.warning("  %s %s (attempt %d, %s): %s", ident, failure.reason, attempts,
                    "parked" if parked else "will retry", failure.detail)
        return parked

    def _stored(self, year: int) -> tuple:
        """The year's files in ADLS, listed once per run. Fails closed."""
        if year not in self._years:
            try:
                # Always a listing: an out-of-date _inventory.json would make us
                # overwrite documents that exist.
                self.index.ensure_synced(self.fs, year, force=True)
            except Exception as e:
                raise StorageUnavailable(
                    f"cannot read the files already stored for {year}: {e}") from e
            self._years[year] = tuple(
                {p.lower(): p for p in paths_for_year(self.conn, dataset, year)}
                for dataset in (PDF_DATASET, APP_DATASET))
        return self._years[year]

    def _as_stored(self, r: Record) -> Record:
        """The record under the name and year ADLS uses for it."""
        if r.language == "english" and _REPORT.fullmatch(r.key):
            r = replace(r, key=f"{r.key}_EN")
        m = _REPORT_YEAR.fullmatch(r.key)
        year = int(m.group(1)) if m else r.year
        if year == r.year or not 1950 <= year <= date.today().year + 1:
            return r
        # Filed under the year in its name, unless it is already under the other.
        pdfs, apps = self._stored(r.year)
        here = (f"year={r.year}/{r.language}/{r.key}.pdf".lower() in pdfs
                or f"year={r.year}/{r.key}.json".lower() in apps)
        return r if here else replace(r, year=year)

    def _process(self, r: Record, ident: str, listed: Record) -> str:
        """r is the record as stored, listed is what the source gave (for fetch)."""
        pdfs, apps = self._stored(r.year)
        pdf_rel = f"year={r.year}/{r.language}/{r.key}.pdf"
        app_rel = f"year={r.year}/{r.key}.json"
        stored_pdf = pdfs.get(pdf_rel.lower())
        english = r.language == "english"
        if (english and app_rel.lower() in apps) or (not english and stored_pdf):
            return "already_stored"
        if self._statuses.get(ident) == "dead":
            return "parked"
        if self.dry_run:
            log.info("  [dry-run] would %s %s",
                     "build from the stored PDF:" if stored_pdf else "fetch", ident)
            return "would_store"

        data = self._read_stored(stored_pdf) if stored_pdf else None
        if data is not None:
            return self._store(r, ident, listed, data, stored_pdf)

        self._wait()
        data = self.source.fetch(listed)
        if not isinstance(data, (bytes, bytearray)):
            raise DocFailure("bad_format",
                             f"fetch() returned {type(data).__name__}, not bytes")
        data = bytes(data)
        if self._batch_size:
            self._batch.append((r, ident, listed, data))
            if len(self._batch) >= self._batch_size:
                self._flush_batch()
            return "batched"
        return self._store(r, ident, listed, data, None)

    def _flush_batch(self) -> None:
        """Process a downloaded batch while the portal cools down."""
        if not self._batch:
            return
        batch, self._batch = self._batch, []
        PACER.hold(BATCH_COOLDOWN, "SC fetch batch cooldown")
        years, keys = set(), set()
        for r, ident, listed, data in batch:
            try:
                outcome = self._store(r, ident, listed, data, None)
            except _FATAL:
                raise
            except Exception as e:
                if not self.stop.is_set():
                    self._failed(r, ident, e)
                continue
            self._record_outcome(ident, outcome)
            years.add(r.year)
            if r.language == "english" and outcome in ("stored", "stored_from_pdf"):
                keys.add(f"{r.key}.json")
        self.flush()
        if years and not self.dry_run and not self.stop.is_set():
            self._chunk(years, keys)

    def _chunk(self, years: set, keys: set) -> None:
        """Run Stage B chunking for years touched by this batch."""
        # CPU defaults buffer 2000 sentences; smaller batches avoid a native crash.
        env = os.environ.copy()
        env.update({"SENT_BATCH": "256", "CHUNK_BATCH": "32",
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "SC_CHUNK_KEYS": ",".join(sorted(keys))})
        for year in sorted(years):
            log.info("  chunking newly stored SC judgments for %d", year)
            result = subprocess.run(
                [sys.executable, str(CHUNK_SCRIPT), "--year-range",
                 str(year), str(year), "--stage", "chunk", "--no-gpu"],
                cwd=str(CHUNK_SCRIPT.parents[2]), check=False, env=env,
            )
            if result.returncode:
                log.warning("  chunk stage failed for %d (exit %d)", year,
                            result.returncode)
                self.stats["chunk_failed"] += 1
            else:
                self.stats["chunk_batches"] += 1

    def _store(self, r: Record, ident: str, listed: Record, data: bytes,
               stored_pdf: Optional[str]) -> str:
        """Turn one PDF (fetched or already stored) into pdf/ + app/ documents."""
        pdfs, apps = self._stored(r.year)
        pdf_rel = stored_pdf or f"year={r.year}/{r.language}/{r.key}.pdf"
        app_rel = f"year={r.year}/{r.key}.json"
        problem, text = inspect_pdf(data)
        if problem in ("bad_format", "truncated_pdf"):
            raise DocFailure(problem, f"{len(data)} bytes, starts {data[:40]!r}")
        self._fetch_streak = 0

        digest = hashlib.sha256(data).hexdigest()
        cnr = str(r.cnr or "").strip()
        for path, other in self.conn.execute(
                "SELECT path, cnr FROM sc_pdfs WHERE sha256=?", (digest,)).fetchall():
            if path.lower() == pdf_rel.lower():
                continue
            if path.lower() not in self._stored(int(path[5:9]))[0]:
                with self.conn:   # that file has since been deleted from ADLS
                    self.conn.execute("DELETE FROM sc_pdfs WHERE sha256=? AND path=?",
                                      (digest, path))
            elif not (cnr and other and cnr.upper() != other.upper()):
                # Different CNRs are connected cases; anything else is a duplicate.
                raise DocFailure("duplicate_pdf", f"same file as {path}", permanent=True)

        if stored_pdf is None:
            self._upload(PDF_ROOT, pdf_rel, pdf_rel, data, PDF_DATASET, "upload_fail")
            pdfs[pdf_rel.lower()] = pdf_rel
        with self.conn:
            self.conn.execute("INSERT INTO sc_pdfs VALUES (?,?,?)"
                              " ON CONFLICT(sha256, path) DO UPDATE SET"
                              " cnr=excluded.cnr WHERE excluded.cnr<>''",
                              (digest, pdf_rel, cnr))
        if r.language != "english":
            return "stored_pdf_only"
        if problem:
            # The PDF is kept; a document without text would be dropped by Stage B.
            raise DocFailure(problem, pdf_rel, permanent=True)

        body = json.dumps(build_app_doc(r, text), ensure_ascii=False, default=str)
        self._upload(APP_ROOT, f"{r.year}/{r.key}.json", app_rel,
                     body.encode("utf-8", "replace"), APP_DATASET, "app_upload_fail")
        apps[app_rel.lower()] = app_rel
        return "stored_from_pdf" if stored_pdf else "stored"

    def _read_stored(self, rel_path: str) -> Optional[bytes]:
        """A usable copy of the PDF from ADLS, or None to fetch it again."""
        try:
            data = self.reader(f"{PDF_ROOT}/{rel_path}")
        except Exception as e:
            # Unknown whether it is usable: do not ask the source for it again.
            raise DocFailure("storage_read_fail", f"{rel_path}: {e}")
        if data is None or inspect_pdf(data)[0] in ("bad_format", "truncated_pdf"):
            log.warning("  stored PDF is missing or broken, fetching again: %s", rel_path)
            return None
        return data

    def _upload(self, root: str, blob_rel: str, index_rel: str, data: bytes,
                dataset: str, reason: str) -> None:
        err = ""
        for attempt in range(UPLOAD_RETRIES):
            err = self.uploader(f"{root}/{blob_rel}", data)
            if not err:
                file_insert(self.conn, index_rel, dataset, len(data),
                            datetime.now(timezone.utc).isoformat())
                self._upload_streak = 0
                return
            if attempt < UPLOAD_RETRIES - 1 and self.stop.wait(2 ** attempt):
                break
        self._upload_streak += 1
        raise DocFailure(reason, f"{blob_rel}: {err}")
