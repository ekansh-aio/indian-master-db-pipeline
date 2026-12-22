"""
SQLite index for the HC scraper: what makes a run resume-safe and duplicate-free.

Tables:
  files              one row per object confirmed in ADLS (pdf/ and app/ JSON),
                     written only after the upload succeeded.
  failures           one row per judgment that did not complete, with the reason.
                     status "retry" is searched again next run; "dead" is parked.
  windows_done       date windows whose search results were walked to the end.
  scrape_progress    resume cursor per court (contiguous high-water mark).
  synced_partitions  year= partitions whose existing ADLS files were imported,
                     so history from earlier pipelines is not downloaded again.
  inventory_dirty    year= partitions whose _inventory.json is behind this DB.

Schema changes are applied on open, so older tracker DBs keep working.

Thread safety: all public functions acquire _lock before touching a connection.
SQLite connections are opened with timeout=15 so workers queue instead of
immediately raising OperationalError under write contention.
"""

import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

_DDL = """
CREATE TABLE IF NOT EXISTS files (
    path        TEXT PRIMARY KEY,
    dataset     TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL DEFAULT 0,
    uploaded_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS files_dataset ON files (dataset);

CREATE TABLE IF NOT EXISTS scrape_progress (
    court           TEXT NOT NULL,
    bench           TEXT NOT NULL,
    scraped_through TEXT NOT NULL,
    PRIMARY KEY (court, bench)
);

CREATE TABLE IF NOT EXISTS failures (
    doc_key       TEXT PRIMARY KEY,
    court         TEXT NOT NULL,
    bench         TEXT NOT NULL DEFAULT '',
    decision_date TEXT,
    reason        TEXT NOT NULL,
    detail        TEXT NOT NULL DEFAULT '',
    attempts      INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL,
    raw           TEXT NOT NULL DEFAULT '',
    updated_at    TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS failures_court ON failures (court, status);

CREATE TABLE IF NOT EXISTS windows_done (
    court        TEXT NOT NULL,
    from_date    TEXT NOT NULL,
    to_date      TEXT NOT NULL,
    completed_on TEXT NOT NULL,
    PRIMARY KEY (court, from_date, to_date)
);

CREATE TABLE IF NOT EXISTS synced_partitions (
    dataset   TEXT NOT NULL,
    year      INTEGER NOT NULL,
    files     INTEGER NOT NULL,
    source    TEXT NOT NULL,
    synced_at TEXT NOT NULL,
    PRIMARY KEY (dataset, year)
);

CREATE TABLE IF NOT EXISTS inventory_dirty (
    dataset TEXT NOT NULL,
    year    INTEGER NOT NULL,
    PRIMARY KEY (dataset, year)
);
"""

# Single lock for all DB access — WAL allows concurrent reads but we use
# a single connection shared across threads, so all calls must serialise.
_lock = threading.Lock()


def doc_key(path: str) -> Optional[str]:
    """Identity of a judgment, "<court>/<file stem>", from a partitioned path.

    Year and bench are deliberately left out. The stem is CNR + order number +
    date and is also the Elasticsearch doc_id, so the same stem under another
    year= or bench= folder is the same judgment, not a new one.
    """
    parts = path.split("/")
    court = next((p[6:] for p in parts if p.startswith("court=")), None)
    if not court:
        return None
    return f"{court}/{parts[-1].rsplit('.', 1)[0]}"


def _year_of(path: str) -> Optional[int]:
    if path.startswith("year=") and path[5:9].isdigit():
        return int(path[5:9])
    return None


def _migrate(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(files)")}
    if "doc_key" not in cols:
        conn.execute("ALTER TABLE files ADD COLUMN doc_key TEXT")
        rows = conn.execute("SELECT path FROM files").fetchall()
        conn.executemany("UPDATE files SET doc_key=? WHERE path=?",
                         ((doc_key(r[0]), r[0]) for r in rows))
    conn.execute("CREATE INDEX IF NOT EXISTS files_doc_key ON files (dataset, doc_key)")


def get_conn(db_path: Path) -> sqlite3.Connection:
    """
    Open (or create) the SQLite DB.

    timeout=15: worker threads wait up to 15 s on lock contention before
    raising OperationalError, rather than failing immediately.
    """
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=15)
    conn.row_factory = sqlite3.Row
    with _lock:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=15000")
        conn.executescript(_DDL)
        _migrate(conn)
        conn.commit()
    return conn


def acquire_run_lock(db_path: Path) -> sqlite3.Connection:
    """Hold an exclusive lock for the life of the process: one run per DB.

    Two scrapers on the same index would both see a judgment as missing and both
    download it. SQLite's file lock works on every OS and is released by the OS
    if the process dies, so a crash never leaves a stale lock behind. Keep the
    returned connection open; closing it releases the lock.
    """
    lock = sqlite3.connect(f"{db_path}.lock", timeout=0, isolation_level=None,
                           check_same_thread=False)
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError:
        lock.close()
        raise RuntimeError(f"another scraper run is already using {db_path}")
    return lock


# ── file tracking ──────────────────────────────────────────────────────────────

def file_exists(conn: sqlite3.Connection, path: str) -> bool:
    with _lock:
        row = conn.execute("SELECT 1 FROM files WHERE path=?", (path,)).fetchone()
    return row is not None


def find_doc(conn: sqlite3.Connection, dataset: str, key: str) -> Optional[str]:
    """Return the stored path of this judgment in a dataset, or None."""
    with _lock:
        row = conn.execute(
            "SELECT path FROM files WHERE dataset=? AND doc_key=? ORDER BY path LIMIT 1",
            (dataset, key),
        ).fetchone()
    return row[0] if row else None


def file_insert(conn: sqlite3.Connection, path: str, dataset: str,
                size_bytes: int, uploaded_at: str) -> None:
    """Record a successfully uploaded file. Safe to call twice; a file stored
    again over an older one gets its new size."""
    year = _year_of(path)
    with _lock, conn:
        conn.execute(
            "INSERT INTO files(path, dataset, size_bytes, uploaded_at, doc_key)"
            " VALUES (?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET"
            " size_bytes=excluded.size_bytes, uploaded_at=excluded.uploaded_at",
            (path, dataset, size_bytes, uploaded_at, doc_key(path)),
        )
        if year is not None:
            conn.execute("INSERT OR IGNORE INTO inventory_dirty VALUES (?,?)",
                         (dataset, year))


def file_size(conn: sqlite3.Connection, path: str) -> int:
    """Stored size of an indexed file; 0 when unknown (indexed from an inventory)."""
    with _lock:
        row = conn.execute("SELECT size_bytes FROM files WHERE path=?",
                           (path,)).fetchone()
    return row[0] if row else 0


def file_count(conn: sqlite3.Connection, dataset: str) -> int:
    with _lock:
        row = conn.execute(
            "SELECT COUNT(*) FROM files WHERE dataset=?", (dataset,)
        ).fetchone()
    return row[0] if row else 0


def paths_for_year(conn: sqlite3.Connection, dataset: str, year: int) -> list[str]:
    """Return all tracked paths for a given year= partition."""
    with _lock:
        rows = conn.execute(
            "SELECT path FROM files WHERE dataset=? AND path LIKE ?",
            (dataset, f"year={year}/%"),
        ).fetchall()
    return sorted(r[0] for r in rows)


# ── history imported from ADLS ─────────────────────────────────────────────────

def is_synced(conn: sqlite3.Connection, dataset: str, year: int) -> bool:
    with _lock:
        row = conn.execute(
            "SELECT 1 FROM synced_partitions WHERE dataset=? AND year=?",
            (dataset, year),
        ).fetchone()
    return row is not None


def add_history(conn: sqlite3.Connection, dataset: str, year: int,
                paths: Iterable[str], source: str,
                gone: Iterable[str] = (), sizes: Optional[dict] = None) -> int:
    """Import existing ADLS paths, forget `gone` ones, mark the partition synced.

    sizes ({path: bytes}, from a listing) replaces the recorded sizes.
    One transaction: all of the partition is recorded, or none of it.
    """
    paths = list(paths)
    sizes = sizes or {}
    with _lock, conn:
        conn.executemany("DELETE FROM files WHERE dataset=? AND path=?",
                         [(dataset, p) for p in gone])
        conn.executemany(
            "INSERT INTO files(path, dataset, size_bytes, uploaded_at, doc_key)"
            " VALUES (?,?,?,'',?) ON CONFLICT(path) DO UPDATE SET"
            " size_bytes=excluded.size_bytes WHERE excluded.size_bytes > 0",
            ((p, dataset, sizes.get(p, 0), doc_key(p)) for p in paths),
        )
        conn.execute(
            "INSERT OR REPLACE INTO synced_partitions VALUES (?,?,?,?,datetime('now'))",
            (dataset, year, len(paths), source),
        )
    return len(paths)


def dirty_years(conn: sqlite3.Connection, dataset: str) -> list[int]:
    """The partitions awaiting an inventory write."""
    with _lock:
        rows = conn.execute(
            "SELECT year FROM inventory_dirty WHERE dataset=?", (dataset,)
        ).fetchall()
    return sorted(r[0] for r in rows)


def clear_dirty(conn: sqlite3.Connection, dataset: str, year: int,
                written: Iterable[str]) -> None:
    """Drop the flag once the inventory holds `written`.

    Called after the write, so a run killed during it leaves the flag in place.
    A file indexed meanwhile is not in `written` and also keeps the flag.
    """
    with _lock, conn:
        rows = conn.execute(
            "SELECT path FROM files WHERE dataset=? AND path LIKE ?",
            (dataset, f"year={year}/%"),
        ).fetchall()
        if {r[0] for r in rows} <= set(written):
            conn.execute("DELETE FROM inventory_dirty WHERE dataset=? AND year=?",
                         (dataset, year))


# ── failures (retry queue + dead letters) ──────────────────────────────────────

def record_failure(conn: sqlite3.Connection, key: str, court: str, bench: str,
                   decision_date: Optional[str], reason: str, detail: str,
                   raw: str, permanent: bool, max_attempts: int) -> tuple[int, str]:
    """Count one failed attempt. Returns (attempts, status).

    A failure is parked as "dead" when retrying cannot help (permanent), when it
    has used up its attempts, or when it has no decision date to search it by.
    """
    with _lock, conn:
        row = conn.execute("SELECT attempts FROM failures WHERE doc_key=?",
                           (key,)).fetchone()
        attempts = (row[0] if row else 0) + 1
        dead = permanent or not decision_date or attempts >= max_attempts
        status = "dead" if dead else "retry"
        conn.execute(
            "INSERT OR REPLACE INTO failures(doc_key, court, bench, decision_date,"
            " reason, detail, attempts, status, raw, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,datetime('now'))",
            (key, court, bench, decision_date, reason, detail[:500],
             attempts, status, raw),
        )
    return attempts, status


def clear_failure(conn: sqlite3.Connection, key: str) -> None:
    with _lock, conn:
        conn.execute("DELETE FROM failures WHERE doc_key=?", (key,))


def failure_statuses(conn: sqlite3.Connection, court: str) -> dict[str, str]:
    with _lock:
        rows = conn.execute("SELECT doc_key, status FROM failures WHERE court=?",
                            (court,)).fetchall()
    return {r[0]: r[1] for r in rows}


def dead_reasons(conn: sqlite3.Connection, court: str) -> dict[str, str]:
    """{doc_key: reason} of this court's parked judgments."""
    with _lock:
        rows = conn.execute("SELECT doc_key, reason FROM failures WHERE court=?"
                            " AND status='dead'", (court,)).fetchall()
    return {r[0]: r[1] for r in rows}


def pending_failures(conn: sqlite3.Connection, court: str) -> list[sqlite3.Row]:
    """Failures of this court still waiting for a retry, oldest date first."""
    with _lock:
        return conn.execute(
            "SELECT * FROM failures WHERE court=? AND status='retry'"
            " ORDER BY decision_date, doc_key",
            (court,),
        ).fetchall()


def failure_span(decision_date: str) -> tuple[str, str]:
    """The days to search for a failure: its date, or for "YYYY-MM" that month."""
    if len(decision_date) != 7:
        return decision_date, decision_date
    start = datetime.strptime(decision_date, "%Y-%m").date()
    following = (start + timedelta(days=32)).replace(day=1)
    return start.isoformat(), (following - timedelta(days=1)).isoformat()


def requeue_dead(conn: sqlite3.Connection, court: Optional[str] = None) -> int:
    """Give parked failures a fresh set of attempts (e.g. after a parser fix)."""
    sql = ("UPDATE failures SET status='retry', attempts=0"
           " WHERE status='dead' AND decision_date IS NOT NULL")
    with _lock, conn:
        cur = conn.execute(sql + (" AND court=?" if court else ""),
                           (court,) if court else ())
    return cur.rowcount


def failure_summary(conn: sqlite3.Connection) -> list[tuple[str, str, int]]:
    with _lock:
        rows = conn.execute(
            "SELECT status, reason, COUNT(*) FROM failures"
            " GROUP BY status, reason ORDER BY status, reason"
        ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


# ── scrape progress ────────────────────────────────────────────────────────────

def mark_window_done(conn: sqlite3.Connection, court: str, from_date: str,
                     to_date: str, completed_on: Optional[str] = None,
                     first: Optional[str] = None) -> None:
    """Record a fully walked window and advance the court's cursor."""
    completed_on = completed_on or date.today().isoformat()
    with _lock, conn:
        conn.execute("INSERT OR REPLACE INTO windows_done VALUES (?,?,?,?)",
                     (court, from_date, to_date, completed_on))
        _advance_cursor(conn, court, from_date, to_date, first)


def advance_cursor(conn: sqlite3.Connection, court: str, from_date: str,
                   to_date: str, first: Optional[str] = None) -> None:
    """Move the cursor over a window that is already recorded as finished."""
    with _lock, conn:
        _advance_cursor(conn, court, from_date, to_date, first)


def _advance_cursor(conn: sqlite3.Connection, court: str, from_date: str,
                    to_date: str, first: Optional[str]) -> None:
    """Caller holds the lock and the transaction.

    Only over contiguous ground: a window that starts after a gap leaves the
    cursor where it was, so an automatic resume still covers the gap. With `first`
    (where automatic runs begin) the stretch before the very first window counts
    as a gap too. Never past today: later judgments do not exist yet.
    """
    to_date = min(to_date, date.today().isoformat())
    if to_date < from_date:
        return
    cursor = conn.execute(
        "SELECT MAX(scraped_through) FROM scrape_progress WHERE court=?",
        (court,),
    ).fetchone()[0]
    if cursor:
        next_day = (datetime.strptime(cursor, "%Y-%m-%d")
                    + timedelta(days=1)).strftime("%Y-%m-%d")
        if from_date > next_day or to_date <= cursor:
            return
    elif first and from_date > first:
        return
    conn.execute(
        "INSERT INTO scrape_progress(court, bench, scraped_through)"
        " VALUES (?,'__all__',?)"
        " ON CONFLICT(court, bench)"
        " DO UPDATE SET scraped_through=excluded.scraped_through",
        (court, to_date),
    )


def window_settled(conn: sqlite3.Connection, court: str, from_date: str,
                   to_date: str, settle_days: int, recheck_for: int = 0,
                   recheck_every: int = 0, today: Optional[str] = None) -> bool:
    """True if this window was already walked late enough to be complete.

    The portal publishes some judgments days after their decision date, so a
    walk made within settle_days of the window's end does not count as final.
    It also adds a few much later. So until one walk was made recheck_for days
    after the window ended, the window is due again recheck_every days after
    its last walk.
    """
    today = today or date.today().isoformat()
    with _lock:
        row = conn.execute(
            "SELECT 1 FROM windows_done WHERE court=? AND from_date<=? AND to_date>=?"
            " AND completed_on >= date(?, ?)"
            " AND (completed_on >= date(?, ?) OR completed_on > date(?, ?)) LIMIT 1",
            (court, from_date, to_date, to_date, f"+{settle_days} days",
             to_date, f"+{recheck_for} days", today, f"-{recheck_every} days"),
        ).fetchone()
    return row is not None


def all_progress(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    with _lock:
        rows = conn.execute(
            "SELECT court, bench, scraped_through"
            " FROM scrape_progress ORDER BY court, bench"
        ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]
