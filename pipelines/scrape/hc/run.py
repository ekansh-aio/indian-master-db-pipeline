#!/usr/bin/env python3
"""
HC India — eCourts scraper: portal → ADLS pdf/ + app/

Downloads judgments from the eCourts portal (judgments.ecourts.gov.in), stores
each PDF, and builds the app/ document Stage B (pipelines/process/hc.py) reads.

ADLS output layout:
  pdf/High_Court_Judgements/year=Y/court=C/bench=B/{file}.pdf
  app/High_Court_Judgements/year=Y/court=C/bench=B/{file}.json   (text + metadata)
  .../year=Y/_inventory.json   (both trees; merged, never overwritten blindly)

Resume and duplicates (SQLite, see tracker.py):
  - Before a year is touched, the files ADLS already holds for it (from this or
    an earlier pipeline) are indexed, so they are not downloaded again. A stored
    PDF without an app/ doc is turned into one straight from ADLS.
  - Each court is walked month by month, oldest first. A month is marked done
    only after all its results were processed, and is skipped on later runs once
    that happened at least OVERLAP_DAYS after it ended (--rescan overrides).
    Months that ended under RECHECK_FOR_DAYS ago are searched again every
    RECHECK_EVERY_DAYS, for judgments the portal publishes late.
  - A month is not marked done, and the run exits with 1, when the portal
    returns fewer results than it announced, returns nothing without saying the
    month is empty, or when many of its judgments fail (over LOSS_RATIO of them
    and at least LOSS_MIN, or all of them): that looks like a portal change, not
    a few bad files. Scans that need OCR do not count; they are stored.
  - A stored PDF smaller than 1 KB is opened, and if it is a portal error page
    it is fetched again when its month is walked (--sync-index reads sizes).
  - A judgment that fails is recorded with the reason and retried on later runs,
    up to SCRAPE_MAX_ATTEMPTS (default 3), then parked (--retry-dead revives).
  - Only one run at a time may use a tracker DB.

Safe to stop with Ctrl-C (press twice to force) and to run again.

Prerequisites:
  1. Put local scraper assets in pipelines/scrape/hc/assets/:
       - court-codes.json
       - captcha.onnx
  2. Or keep using a legacy indian-high-court-judgments checkout via
     SCRAPER_REPO / --scraper-repo as fallback.
  3. pip install -r requirements.txt

Usage:
  python pipelines/scrape/hc/run.py --court 33~10 --start-date 2024-01-01 --end-date 2024-01-31
  python pipelines/scrape/hc/run.py --all-courts --start-date 2024-01-01 --end-date 2024-03-31
  python pipelines/scrape/hc/run.py --court 33~10 --dry-run
  python pipelines/scrape/hc/run.py --status       # progress and failures
"""

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

from azure.core.exceptions import ResourceNotFoundError
from azure.storage.filedatalake import DataLakeServiceClient, ContentSettings

from pipelines.scrape.hc.tracker import (
    acquire_run_lock, advance_cursor, all_progress, failure_span,
    failure_summary, file_count, get_conn, mark_window_done, pending_failures, record_failure, requeue_dead,
    window_settled,
)
from pipelines.scrape.hc.downloader import CourtScraper, SearchError, _parse_pdf_link_payload
from pipelines.scrape.hc.pacer import DEFAULT_MAX_RPS, PACER, PortalAbort
from pipelines.scrape.hc.session import ECourtSession, ROOT_URL, PDF_LINK_URL
from pipelines.scrape.hc.storage_index import Dataset, StorageIndex

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    stream=sys.stdout,
    force=True,
)
log = logging.getLogger("hc.scrape")
logging.getLogger("azure").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("pypdf").setLevel(logging.ERROR)

# ── Config ─────────────────────────────────────────────────────────────────────
ACCOUNT_NAME = os.getenv("ADLS_ACCOUNT_NAME", "")
ACCOUNT_KEY  = os.getenv("ADLS_ACCOUNT_KEY", "")
SAS_TOKEN    = os.getenv("ADLS_SAS_TOKEN", "")
CONTAINER    = os.getenv("ADLS_CONTAINER_NAME") or os.getenv("ADLS_CONTAINER", "raw")
ADLS_PREFIX  = "pdf/High_Court_Judgements"
APP_PREFIX   = "app/High_Court_Judgements"
DATASET      = "HC_Scraped"
APP_DATASET  = "High_Court_Judgements"

DB_PATH     = Path(__file__).parent / "scrape.db"
APP_DB_PATH = Path(__file__).parent / "upload_tracker.db"

# Madras has two bench filters ("1", "2") — add more here as needed
DIST_CODES_BY_COURT = {
    "33~10": ("1", "2"),
}

DEFAULT_BOOTSTRAP = "2008-01-01"
OVERLAP_DAYS      = 14   # the portal can publish a judgment this long after its date
RECHECK_FOR_DAYS   = int(os.getenv("SCRAPE_RECHECK_FOR_DAYS", "365"))
RECHECK_EVERY_DAYS = int(os.getenv("SCRAPE_RECHECK_EVERY_DAYS", "30"))
LOSS_RATIO        = 0.02  # failed share of a month's judgments that fails the run
LOSS_MIN          = 5
MAX_DOC_ATTEMPTS  = int(os.getenv("SCRAPE_MAX_ATTEMPTS", "3"))
FLUSH_SECONDS     = int(os.getenv("SCRAPE_FLUSH_SECONDS", "1800"))
MAX_RPS           = float(os.getenv("SCRAPE_MAX_RPS", str(DEFAULT_MAX_RPS)))
ASSETS_DIR        = Path(__file__).parent / "assets"

STAT_KEYS = (
    "downloaded", "backfilled", "skipped", "parked",
    "uploaded", "upload_fail", "app_uploaded", "app_upload_fail",
    "download_fail", "parse_fail", "no_text", "storage_fail", "errors",
)

# ── Shutdown ───────────────────────────────────────────────────────────────────
_shutdown = threading.Event()


def _handle_signal(*_):
    if _shutdown.is_set():
        os._exit(1)
    _shutdown.set()
    print("\n[hc.scrape] Interrupted — stopping after current tasks...", flush=True)


# ── ADLS helpers ───────────────────────────────────────────────────────────────

def _make_adls_client() -> DataLakeServiceClient:
    url = f"https://{ACCOUNT_NAME}.dfs.core.windows.net"
    return DataLakeServiceClient(
        account_url=url,
        credential=SAS_TOKEN if SAS_TOKEN else ACCOUNT_KEY,
        connection_timeout=60,
        read_timeout=120,
    )


def _make_fs():
    return _make_adls_client().get_file_system_client(CONTAINER)


def _make_uploader(fs):
    """Return a callable(adls_path, data_bytes) → error_str | '' for one ADLS fs client."""
    def upload(adls_path: str, data: bytes) -> str:
        content_type = (
            "application/pdf"
            if adls_path.lower().endswith(".pdf")
            else "application/json"
        )
        try:
            fc = fs.get_file_client(adls_path)
            fc.upload_data(
                data,
                overwrite=True,
                content_settings=ContentSettings(content_type=content_type),
            )
            return ""
        except Exception as e:
            return str(e) or type(e).__name__
    return upload


def _make_reader(fs):
    """Return a callable(adls_path) → bytes, or None if the file does not exist."""
    def read(adls_path: str) -> Optional[bytes]:
        try:
            return fs.get_file_client(adls_path).download_file().readall()
        except ResourceNotFoundError:
            return None
    return read


def _make_index(conn, app_conn) -> StorageIndex:
    return StorageIndex([
        Dataset(conn, DATASET, ADLS_PREFIX, ".pdf", "hc_pdfs", year_relative=False),
        Dataset(app_conn, APP_DATASET, APP_PREFIX, ".json", "hc", year_relative=True),
    ])


# ── Court codes ────────────────────────────────────────────────────────────────

def _resolve_asset_paths(scraper_repo: Optional[Path]) -> tuple[Path, Path]:
    local_court_codes = ASSETS_DIR / "court-codes.json"
    local_captcha = ASSETS_DIR / "captcha.onnx"
    if local_court_codes.exists() and local_captcha.exists():
        return local_court_codes, local_captcha

    if scraper_repo:
        legacy_court_codes = scraper_repo / "court-codes.json"
        legacy_captcha = scraper_repo / "src" / "captcha_solver" / "captcha.onnx"
        if legacy_court_codes.exists() and legacy_captcha.exists():
            return legacy_court_codes, legacy_captcha

    missing = []
    if not local_court_codes.exists():
        missing.append(str(local_court_codes))
    if not local_captcha.exists():
        missing.append(str(local_captcha))
    if scraper_repo:
        missing.append(f"{scraper_repo / 'court-codes.json'}")
        missing.append(f"{scraper_repo / 'src' / 'captcha_solver' / 'captcha.onnx'}")
    raise FileNotFoundError("HC scraper assets not found. Checked: " + ", ".join(missing))


def _load_court_codes(court_codes_path: Path) -> dict:
    path = court_codes_path
    if not path.exists():
        raise FileNotFoundError(f"court-codes.json not found at {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Single-URL resolver ────────────────────────────────────────────────────────

def resolve_pdf_url(fragment: str, court_code: str, captcha_model_path: Path) -> str:
    """
    Resolve the complete eCourts PDF URL for one fragment
    (e.g. "cnrorders/taphc/orders/2017/x.pdf").

    The returned URL is session-bound — it only works with the cookies from
    this session (JSESSION + JUDGEMENTSSEARCH_SESSID), so use it immediately.
    """
    session = ECourtSession(court_code, captcha_model_path)
    session.init()
    session.refresh_token()

    payload              = _parse_pdf_link_payload()
    payload["path"]      = fragment
    payload["val"]       = "0"
    payload["app_token"] = session.app_token

    resp = session.request_api("POST", PDF_LINK_URL, payload)
    try:
        rd = resp.json()
    except ValueError:
        raise RuntimeError(f"non-JSON response resolving {fragment}: {resp.text[:200]}")

    if "outputfile" not in rd:
        raise RuntimeError(f"no outputfile for {fragment}: {rd}")
    return ROOT_URL + rd["outputfile"]


# ── Date windows ───────────────────────────────────────────────────────────────

def _month_windows(start_date: str, end_date: str) -> list[tuple[str, str]]:
    """Split a date range into calendar months, oldest first."""
    day, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    windows = []
    while day <= end:
        next_month = (day.replace(day=1) + timedelta(days=32)).replace(day=1)
        windows.append((day.isoformat(),
                        min(end, next_month - timedelta(days=1)).isoformat()))
        day = next_month
    return windows


def _group_dates(dates) -> list[tuple[str, str]]:
    """Turn a set of YYYY-MM-DD dates into windows of consecutive days."""
    windows: list[list[str]] = []
    for d in sorted(set(dates)):
        # Split at month ends too: an undated failure is filed under its month.
        if windows and d[:7] == windows[-1][1][:7] \
                and date.fromisoformat(d) - date.fromisoformat(windows[-1][1]) \
                <= timedelta(days=1):
            windows[-1][1] = d
        else:
            windows.append([d, d])
    return [(a, b) for a, b in windows]


def _resolve_start_date(court_code: str, conn,
                        explicit_start: Optional[str]) -> str:
    """Pick the start date for this court's scrape run.

    The cursor only moves over contiguous finished windows, so resume from it,
    stepping back OVERLAP_DAYS to catch late-appearing judgments, and far enough
    to include the months due for a recheck.
    """
    if explicit_start:
        return explicit_start

    court_dates = [row[2] for row in all_progress(conn) if row[0] == court_code]
    if not court_dates:
        return DEFAULT_BOOTSTRAP

    cursor = min(max(court_dates), date.today().isoformat())
    overlap_start = (
        datetime.strptime(cursor, "%Y-%m-%d") - timedelta(days=OVERLAP_DAYS)
    )
    recheck_start = (date.today() - timedelta(days=RECHECK_FOR_DAYS)).replace(day=1)
    return max(DEFAULT_BOOTSTRAP,
               min(overlap_start.strftime("%Y-%m-%d"), recheck_start.isoformat()))


# ── Validation ─────────────────────────────────────────────────────────────────

def _parse_date(s: str, flag: str) -> datetime:
    try:
        return datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        log.error("%s must be YYYY-MM-DD, got: %r", flag, s)
        sys.exit(1)


# ── One court ──────────────────────────────────────────────────────────────────

def _scrape_court(court_code: str, scrapers: list, conn, start: str, end: str,
                  dry_run: bool, rescan: bool, retry_from: str) -> None:
    """Walk one court's windows, then the dates of judgments awaiting a retry.

    Retries stay inside retry_from..end ("" = however old).

    Stops at the first window that cannot be completed (the exception goes to the
    caller), so the resume cursor never jumps over it.
    """
    seen = scrapers[0].seen
    walked: list[tuple[str, str]] = []
    short: list[str] = []

    def walk(from_date: str, to_date: str) -> bool:
        """False if interrupted. An incomplete window goes to `short`."""
        if not all(s.walk(from_date, to_date) for s in scrapers):
            return False
        problem = _window_problem(scrapers)
        if problem:
            log.error("  court=%s %s..%s: %s", court_code, from_date, to_date, problem)
            short.append(f"{from_date}..{to_date} ({problem})")
        else:
            walked.append((from_date, to_date))
        return True

    def covered(decided: str) -> bool:
        first, last = failure_span(decided)
        days = (date.fromisoformat(last) - date.fromisoformat(first)).days + 1
        return all(any(a <= d <= b for a, b in walked) for d in (
            (date.fromisoformat(first) + timedelta(days=n)).isoformat()
            for n in range(days)))

    settled = 0
    for from_date, to_date in _month_windows(start, end):
        if _shutdown.is_set():
            return
        if not rescan and window_settled(conn, court_code, from_date, to_date,
                                         OVERLAP_DAYS, RECHECK_FOR_DAYS,
                                         RECHECK_EVERY_DAYS):
            settled += 1
            if not dry_run:
                advance_cursor(conn, court_code, from_date, to_date,
                               DEFAULT_BOOTSTRAP)
            continue
        if not walk(from_date, to_date):
            return
        if not dry_run and (from_date, to_date) in walked:
            mark_window_done(conn, court_code, from_date, to_date,
                             first=DEFAULT_BOOTSTRAP)
    if settled:
        log.info("  court=%s  %d finished month(s) skipped", court_code, settled)
    if dry_run:
        _raise_if_short(court_code, short)
        return

    # Judgments that failed before and were not met again above.
    due = []
    for f in pending_failures(conn, court_code):
        if f["doc_key"] in seen or covered(f["decision_date"]):
            continue
        first, last = failure_span(f["decision_date"])
        day, stop = max(first, retry_from), min(last, end)
        while day <= stop:
            due.append(day)
            day = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    for from_date, to_date in _group_dates(due):
        if _shutdown.is_set() or not walk(from_date, to_date):
            return

    # Their date was searched and they were not in the results: that is an attempt.
    for f in pending_failures(conn, court_code):
        if f["doc_key"] not in seen and covered(f["decision_date"]):
            attempts, status = record_failure(
                conn, f["doc_key"], court_code, f["bench"], f["decision_date"],
                "not_returned", f"search no longer lists it (was {f['reason']})",
                f["raw"], False, MAX_DOC_ATTEMPTS)
            log.warning("  %s not returned by search (attempt %d, %s)",
                        f["doc_key"], attempts, status)
    _raise_if_short(court_code, short)


def _window_problem(scrapers: list) -> str:
    """Why a walked window cannot count as complete, "" if it can."""
    missing = sum(s.missing for s in scrapers)
    if missing:
        return f"{missing} announced results not returned"
    if any(s.empty_unconfirmed for s in scrapers):
        return "no results and no total from the portal"
    walked = sum(s.walked for s in scrapers)
    lost = sum(s.lost for s in scrapers)
    if (lost >= LOSS_MIN and lost > LOSS_RATIO * walked) or (walked >= 3 and lost == walked):
        return (f"{lost} of {walked} judgments failed (see --status); "
                "if the portal changed, fix the scraper and use --retry-dead")
    return ""


def _raise_if_short(court_code: str, short: list) -> None:
    if short:
        raise SearchError(
            f"{court_code}: not marked finished, run again: {'; '.join(short)}")


# ── Main ───────────────────────────────────────────────────────────────────────

def _banner(msg: str):
    log.info("")
    log.info("-" * 60)
    log.info("  %s", msg)
    log.info("-" * 60)


def run_scrape(
    courts: list[str],
    start_date: Optional[str],
    end_date: str,
    conn,
    app_conn,
    captcha_model_path: Path,
    court_codes_path: Path,
    max_workers: int,
    dry_run: bool,
    limit: Optional[int] = None,
    rescan: bool = False,
    sync_index: bool = False,
) -> dict:
    court_codes = _load_court_codes(court_codes_path)
    total_stats: dict = {"courts_ok": 0, "courts_err": 0, "courts_interrupted": 0,
                         "inventory_fail": 0}
    total_stats.update(dict.fromkeys(STAT_KEYS, 0))

    index = _make_index(conn, app_conn)
    main_fs = _make_fs()
    starts = {c: _resolve_start_date(c, conn, start_date) for c in courts}

    # Index the requested years up front: if ADLS is unreadable, fail before
    # sending the portal anything.
    first_year = int(min(starts.values())[:4])
    for year in range(first_year, int(end_date[:4]) + 1):
        if _shutdown.is_set():
            break
        index.ensure_synced(main_fs, year, force=sync_index)

    def _scrape_one(court_code: str):
        if _shutdown.is_set():
            return None, "interrupted"
        if court_code not in court_codes:
            return None, f"unknown court code {court_code}"

        # Each thread gets its own ADLS fs client (DataLakeServiceClient is not thread-safe)
        fs = _make_fs()
        seen: set = set()
        scrapers = [
            CourtScraper(
                court_code=court_code,
                court_name=court_codes[court_code],
                conn=conn,
                app_conn=app_conn,
                uploader=_make_uploader(fs),
                adls_prefix=ADLS_PREFIX,
                app_prefix=APP_PREFIX,
                captcha_model_path=captcha_model_path,
                dataset=DATASET,
                app_dataset=APP_DATASET,
                dist_code=dist_code,
                index=index,
                fs=fs,
                reader=_make_reader(fs),
                seen=seen,
                dry_run=dry_run,
                stop_event=_shutdown,
                limit=limit,
                max_attempts=MAX_DOC_ATTEMPTS,
            )
            for dist_code in DIST_CODES_BY_COURT.get(court_code, (None,))
        ]
        error = ""
        try:
            _scrape_court(court_code, scrapers, conn, starts[court_code],
                          end_date, dry_run, rescan, start_date or "")
        except PortalAbort as e:
            if not _shutdown.is_set():
                log.error("  stopping the whole run: %s", e)
                _shutdown.set()
            error = f"portal abort: {e}"
        except Exception as e:
            log.error("  court=%s task failed: %s", court_code, e, exc_info=True)
            error = str(e) or type(e).__name__
        stats: dict = {}
        for s in scrapers:
            s.log_summary()
            for k, v in s.stats.items():
                stats[k] = stats.get(k, 0) + v
        if not error and _shutdown.is_set():
            error = "interrupted"
        return stats, error

    def _flush():
        if not dry_run:
            total_stats["inventory_fail"] = index.flush_inventories(main_fs)

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_scrape_one, c): c for c in courts}
            pending = set(futures)
            next_flush = time.monotonic() + FLUSH_SECONDS
            while pending:
                # short timeout so Ctrl-C is noticed promptly on Windows
                done, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for fut in done:
                    court = futures[fut]
                    try:
                        stats, err = fut.result()
                    except Exception as e:
                        stats, err = None, str(e) or type(e).__name__

                    if err == "interrupted":
                        total_stats["courts_interrupted"] += 1
                    elif err:
                        total_stats["courts_err"] += 1
                        log.error("  court=%s error: %s", court, err)
                    else:
                        total_stats["courts_ok"] += 1
                    for k in STAT_KEYS:
                        total_stats[k] += (stats or {}).get(k, 0)

                if pending and time.monotonic() >= next_flush:
                    # Keeps Stage B able to see new docs during a long run.
                    try:
                        _flush()
                    except Exception as e:
                        log.warning("  inventory flush failed, will retry: %s", e)
                    next_flush = time.monotonic() + FLUSH_SECONDS
    finally:
        _flush()

    return total_stats


def _print_status(conn, app_conn) -> None:
    rows = all_progress(conn)
    if rows:
        log.info("Scrape progress (%d entries):", len(rows))
        for court, bench, scraped_through in rows:
            log.info("  court=%-8s bench=%-20s scraped_through=%s",
                     court, bench, scraped_through)
    else:
        log.info("No scrape progress recorded yet.")
    failures = failure_summary(conn)
    if failures:
        log.info("Judgments not completed:")
        for status, reason, count in failures:
            log.info("  %-6s %-18s %d", "parked" if status == "dead" else status,
                     reason, count)
    log.info("Indexed files (pdf/) : %d", file_count(conn, DATASET))
    log.info("Indexed files (app/) : %d", file_count(app_conn, APP_DATASET))


def main():
    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    parser = argparse.ArgumentParser(description="HC eCourts scraper: portal to ADLS pdf/ + app/")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--court",      help="Single court in tilde format (e.g. 33~10)")
    mode.add_argument("--all-courts", action="store_true", help="Scrape all courts")
    mode.add_argument("--status",     action="store_true",
                      help="Print progress and failures, then exit")

    parser.add_argument("--start-date", default=None,
                        help="Start date YYYY-MM-DD (default: auto from progress DB)")
    parser.add_argument("--end-date",   default=datetime.now().strftime("%Y-%m-%d"),
                        help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--workers",    type=int, default=4,
                        help="Parallel courts (default 4)")
    parser.add_argument("--max-rps",    type=float, default=MAX_RPS,
                        help="Ceiling on portal requests per second, all workers "
                             f"together (default {MAX_RPS:g}); lowered by itself "
                             "when the portal struggles")
    parser.add_argument("--scraper-repo", default=None,
                        help="Legacy fallback path to indian-high-court-judgments checkout")
    parser.add_argument("--db-path",    default=None,
                        help="SQLite DB path (default: pipelines/scrape/hc/scrape.db)")
    parser.add_argument("--dry-run",    action="store_true",
                        help="Search and log without downloading or uploading")
    parser.add_argument("--limit",      type=int, default=None,
                        help="Stop after completing this many judgments (for testing)")
    parser.add_argument("--rescan",     action="store_true",
                        help="Search finished months again")
    parser.add_argument("--sync-index", action="store_true",
                        help="Re-index the years by listing ADLS instead of reading inventories")
    parser.add_argument("--retry-dead", action="store_true",
                        help="Give parked failures a new set of attempts")
    args = parser.parse_args()

    db_path = Path(args.db_path) if args.db_path else DB_PATH

    if args.status:
        _print_status(get_conn(db_path), get_conn(APP_DB_PATH))
        sys.exit(0)

    scraper_repo = args.scraper_repo or os.getenv("SCRAPER_REPO")
    scraper_repo = Path(scraper_repo) if scraper_repo else None
    try:
        court_codes_path, captcha_model_path = _resolve_asset_paths(scraper_repo)
    except FileNotFoundError as e:
        log.error(str(e))
        sys.exit(1)

    if not ACCOUNT_NAME:
        log.error("ADLS_ACCOUNT_NAME not set")
        sys.exit(1)

    # Validate before doing any work
    end_dt = _parse_date(args.end_date, "--end-date")
    today = date.today().isoformat()
    if args.end_date > today:
        log.warning("--end-date %s is in the future, using today", args.end_date)
        args.end_date, end_dt = today, _parse_date(today, "--end-date")
    if args.start_date:
        start_dt = _parse_date(args.start_date, "--start-date")
        if start_dt > end_dt:
            log.error("--start-date %s is after --end-date %s",
                      args.start_date, args.end_date)
            sys.exit(1)
    if args.workers < 1:
        log.error("--workers must be at least 1")
        sys.exit(1)
    if args.max_rps <= 0:
        log.error("--max-rps must be above 0")
        sys.exit(1)
    PACER.configure(args.max_rps, _shutdown)

    court_codes = _load_court_codes(court_codes_path)

    if args.court:
        if args.court not in court_codes:
            log.error("Unknown court code %s. Valid codes: %s",
                      args.court, list(court_codes.keys()))
            sys.exit(1)
        courts = [args.court]
    else:
        courts = list(court_codes.keys())

    try:
        # Held until the process exits; a crash releases them.
        locks = [acquire_run_lock(db_path), acquire_run_lock(APP_DB_PATH)]
    except RuntimeError as e:
        log.error(str(e))
        sys.exit(1)

    conn     = get_conn(db_path)
    app_conn = get_conn(APP_DB_PATH)

    if args.retry_dead and not args.dry_run:
        revived = sum(requeue_dead(conn, c) for c in courts)
        log.info("  %d parked judgment(s) queued for retry", revived)

    _banner(
        f"HC Scraper  courts={len(courts)}"
        f"  {args.start_date or 'auto'} to {args.end_date}"
        f"{'  [DRY RUN]' if args.dry_run else ''}"
    )
    log.info("  ADLS account : %s", ACCOUNT_NAME)
    log.info("  Container    : %s", CONTAINER)
    log.info("  Court codes  : %s", court_codes_path)
    log.info("  CAPTCHA model: %s", captcha_model_path)
    if scraper_repo:
        log.info("  Legacy repo  : %s", scraper_repo)
    log.info("  DB           : %s", db_path)
    log.info("  Workers      : %d", args.workers)
    log.info("  Max requests : %g per second", args.max_rps)

    t0 = time.time()
    try:
        stats = run_scrape(
            courts=courts,
            start_date=args.start_date,
            end_date=args.end_date,
            conn=conn,
            app_conn=app_conn,
            captcha_model_path=captcha_model_path,
            court_codes_path=court_codes_path,
            max_workers=args.workers,
            dry_run=args.dry_run,
            limit=args.limit,
            rescan=args.rescan,
            sync_index=args.sync_index,
        )
    finally:
        for lock in locks:
            lock.close()

    _banner("Done")
    elapsed = time.time() - t0
    log.info(
        "  courts ok=%d err=%d interrupted=%d",
        stats["courts_ok"], stats["courts_err"], stats["courts_interrupted"],
    )
    log.info(
        "  downloaded=%d from_storage=%d skipped=%d parked=%d  %.0fs",
        stats["downloaded"], stats["backfilled"], stats["skipped"],
        stats["parked"], elapsed,
    )
    log.info(
        "  failed: download=%d parse=%d no_text=%d storage_read=%d other=%d",
        stats["download_fail"], stats["parse_fail"], stats["no_text"],
        stats["storage_fail"], stats["errors"],
    )
    log.info(
        "  pdf/ uploaded=%d fail=%d   app/ uploaded=%d fail=%d",
        stats["uploaded"],     stats["upload_fail"],
        stats["app_uploaded"], stats["app_upload_fail"],
    )
    _print_status(conn, app_conn)
    if stats["inventory_fail"]:
        log.error("  %d inventory file(s) not written; they are retried next run",
                  stats["inventory_fail"])
    if stats["courts_err"] or stats["inventory_fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
