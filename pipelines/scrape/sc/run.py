#!/usr/bin/env python3
"""
SC India ingest: judgments -> ADLS pdf/ + app/

Sources (--source):
  adls-pdf  PDFs already in pdf/Supreme_Court_Judgements that have no app/ document
  folder    PDFs in a local folder (--folder)
  mine      your own source: pipelines/scrape/sc/my_source.py

Usage:
  python pipelines/scrape/sc/run.py --source adls-pdf --year-range 2025 2026 --dry-run
  python pipelines/scrape/sc/run.py --source folder --folder D:/judgments
  python pipelines/scrape/sc/run.py --source mine --start-date 2026-01-01
  python pipelines/scrape/sc/run.py --status

Then process what was stored:
  python pipelines/process/sc.py --year-range 2025 2026

Safe to stop with Ctrl-C (press twice to force) and to run again.
"""

import argparse
import logging
import os
import signal
import sys
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

from azure.core.exceptions import ResourceNotFoundError
from azure.storage.filedatalake import ContentSettings, DataLakeServiceClient

from pipelines.scrape.hc.pacer import DEFAULT_MAX_RPS, PACER, PortalAbort
from pipelines.scrape.hc.tracker import (
    acquire_run_lock, all_progress, failure_summary, file_count, get_conn,
    pending_failures, requeue_dead,
)
from pipelines.scrape.sc.ingest import (
    APP_DATASET, COURT, PDF_DATASET, PDF_ROOT, SETTLE_DAYS, SCIngest,
    StorageUnavailable,
)
from pipelines.scrape.sc.local_sources import AdlsPdfSource, FolderSource
from pipelines.scrape.sc.source import StopRun

log = logging.getLogger("sc.ingest")

DB_PATH = Path(__file__).parent / "sc_ingest.db"
FIRST_YEAR = 1950

_shutdown = threading.Event()


def _handle_signal(*_):
    if _shutdown.is_set():
        os._exit(1)
    _shutdown.set()
    print("\n[sc.ingest] Interrupted, stopping after the current judgment...", flush=True)


def _make_fs():
    account = os.getenv("ADLS_ACCOUNT_NAME", "")
    credential = os.getenv("ADLS_SAS_TOKEN") or os.getenv("ADLS_ACCOUNT_KEY", "")
    if not account or not credential:
        raise ValueError(
            "set ADLS_ACCOUNT_NAME and ADLS_ACCOUNT_KEY (or ADLS_SAS_TOKEN) in .env")
    client = DataLakeServiceClient(
        account_url=f"https://{account}.dfs.core.windows.net",
        credential=credential, connection_timeout=60, read_timeout=120)
    return client.get_file_system_client(
        os.getenv("ADLS_CONTAINER_NAME") or os.getenv("ADLS_CONTAINER", "raw"))


def _make_uploader(fs):
    def upload(adls_path: str, data: bytes) -> str:
        kind = ("application/pdf" if adls_path.lower().endswith(".pdf")
                else "application/json")
        try:
            fs.get_file_client(adls_path).upload_data(
                data, overwrite=True,
                content_settings=ContentSettings(content_type=kind))
            return ""
        except Exception as e:
            return str(e) or type(e).__name__
    return upload


def _make_reader(fs):
    def read(adls_path: str):
        try:
            return fs.get_file_client(adls_path).download_file().readall()
        except ResourceNotFoundError:
            return None
    return read


def _make_source(args, fs):
    if args.source == "adls-pdf":
        return AdlsPdfSource(fs, PDF_ROOT)
    if args.source == "folder":
        if not args.folder:
            raise ValueError("--source folder needs --folder")
        return FolderSource(Path(args.folder))
    from pipelines.scrape.sc.my_source import MySource   # imported only when used
    return MySource()


def _date(text: str, flag: str) -> date:
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"{flag} must be YYYY-MM-DD, not {text!r}")


def _month_windows(start: date, end: date) -> list:
    windows = []
    while start <= end:
        next_month = (start.replace(day=1) + timedelta(days=32)).replace(day=1)
        windows.append((start, min(end, next_month - timedelta(days=1))))
        start = next_month
    return windows


def _retry_windows(conn, before: date) -> list:
    """The months before `before` that hold judgments awaiting a retry."""
    months = set()
    for failure in pending_failures(conn, COURT):
        try:
            failed = _date(failure["decision_date"], "failure date")
        except ValueError:
            continue
        if failed < before:
            months.add(failed.replace(day=1))
    return [(first, min(before - timedelta(days=1),
                        (first + timedelta(days=32)).replace(day=1) - timedelta(days=1)))
            for first in sorted(months)]


def build_windows(args, source, conn, today: date = None) -> list:
    """The date windows to walk. Raises ValueError on unusable arguments."""
    today = today or date.today()
    years = args.year_range or ([args.year, args.year] if args.year else None)
    if years and (args.start_date or args.end_date):
        raise ValueError("give either years or dates, not both")
    if years:
        first, last = sorted(years)
        if first < FIRST_YEAR or last > today.year:
            raise ValueError(f"years must be between {FIRST_YEAR} and {today.year}")
        start, end = date(first, 1, 1), min(today, date(last, 12, 31))
    else:
        start = _date(args.start_date, "--start-date") if args.start_date else None
        end = min(today, _date(args.end_date, "--end-date")) if args.end_date else today
        older = []
        if start is None:
            if source.name == "folder":
                start = date(FIRST_YEAR, 1, 1)
            elif source.track_windows:
                cursor = next((through for court, _, through in all_progress(conn)
                               if court == COURT), None)
                if not cursor:
                    raise ValueError("nothing to resume from: give --start-date or --year")
                start = (min(today, _date(cursor, "cursor"))
                         - timedelta(days=SETTLE_DAYS))
                older = _retry_windows(conn, start)
            else:
                raise ValueError("give --year, --year-range or --start-date")
        if start > end:
            raise ValueError(f"start {start} is after end {end}")
    # Local sources are read in one go; other sources a month at a time.
    if not source.track_windows:
        return [(start, end)]
    return ([] if years else older) + _month_windows(start, end)


def _print_status(conn) -> None:
    print(f"PDFs indexed     : {file_count(conn, PDF_DATASET)}")
    print(f"app/ docs indexed: {file_count(conn, APP_DATASET)}")
    for court, _, through in all_progress(conn):
        print(f"finished through : {through}")
    failures = failure_summary(conn)
    print("failures         :" + ("" if failures else " none"))
    for status, reason, count in failures:
        print(f"  {'parked' if status == 'dead' else status:7s} {reason:20s} {count}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SC judgments -> ADLS pdf/ + app/")
    p.add_argument("--source", choices=("adls-pdf", "folder", "mine"))
    p.add_argument("--folder", help="folder of PDFs for --source folder")
    p.add_argument("--year", type=int)
    p.add_argument("--year-range", type=int, nargs=2, metavar=("START", "END"))
    p.add_argument("--start-date", help="YYYY-MM-DD")
    p.add_argument("--end-date", help="YYYY-MM-DD (default today)")
    p.add_argument("--dry-run", action="store_true", help="list what would be stored")
    p.add_argument("--limit", type=int, help="stop after storing this many judgments")
    p.add_argument("--english-only", action="store_true",
                   help="skip regional-language PDFs")
    p.add_argument("--rescan", action="store_true", help="search finished windows again")
    p.add_argument("--retry-dead", action="store_true", help="try parked failures again")
    p.add_argument("--max-attempts", type=int,
                   default=int(os.getenv("SCRAPE_MAX_ATTEMPTS", "3")))
    p.add_argument("--max-rps", type=float, default=DEFAULT_MAX_RPS,
                   help="request ceiling for sources that use PACER (default %(default)s)")
    p.add_argument("--db", default=str(DB_PATH), help="tracker database")
    p.add_argument("--status", action="store_true", help="show progress and failures")
    args = p.parse_args(argv)
    if not (args.source or args.status or args.retry_dead):
        p.error("--source is required")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be at least 1")
    if args.max_attempts < 1 or args.max_rps <= 0:
        p.error("--max-attempts and --max-rps must be above 0")
    return args


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True,
                        format="%(asctime)s  %(levelname)-7s  %(message)s")
    for noisy in ("azure", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    args = parse_args(argv)

    db_path = Path(args.db)
    if args.status:
        conn = get_conn(db_path)
        try:
            _print_status(conn)
        finally:
            conn.close()
        return 0
    try:
        lock = acquire_run_lock(db_path)
    except RuntimeError as e:
        log.error("%s", e)
        return 1
    conn, source = None, None
    try:
        conn = get_conn(db_path)
        if args.retry_dead:
            log.info("%d parked failures queued again", requeue_dead(conn, COURT))
            if not args.source:
                return 0
        fs = _make_fs()
        source = _make_source(args, fs)
        windows = build_windows(args, source, conn)
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
        PACER.configure(args.max_rps, _shutdown)
        ingest = SCIngest(
            source, conn, fs, _make_uploader(fs), _make_reader(fs),
            dry_run=args.dry_run, limit=args.limit, rescan=args.rescan,
            english_only=args.english_only,
            max_attempts=args.max_attempts, stop_event=_shutdown)
        try:
            clean = ingest.run(windows)
        finally:
            log.info("Summary: %s", dict(+ingest.stats) or "nothing to do")
    except ValueError as e:
        log.error("%s", e)
        return 2
    except NotImplementedError as e:
        log.error("This source is not written yet: %s", e)
        return 2
    except (StopRun, PortalAbort, StorageUnavailable) as e:
        log.error("Run stopped: %s. Run again to continue.", e)
        return 1
    finally:
        if source is not None:
            source.close()
        if conn is not None:
            conn.close()
        lock.close()
    if not clean:
        log.warning("Finished with work left over: run again to retry (--status shows why)")
    return 0 if clean and not _shutdown.is_set() else 1


if __name__ == "__main__":
    sys.exit(main())
