#!/usr/bin/env python3
"""
Save and restore the HC scraper's tracker DBs around a local test run.

A test run uses the real scrape.db and upload_tracker.db but writes to the local
fake ADLS. Without a restore, later real runs treat those files as already
uploaded and never send them to ADLS.

Usage:
  python tests/local/tracker_snapshot.py save
  python tests/local/tracker_snapshot.py restore
"""

import sqlite3
import sys
from pathlib import Path

NAMES = ("scrape", "upload_tracker")


def copy(src: Path, dst: Path) -> None:
    # backup() includes rows still sitting in the -wal file; a file copy may not.
    a = sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True)
    b = sqlite3.connect(dst)
    a.backup(b)
    a.close()
    b.close()


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("save", "restore"):
        print(__doc__)
        return 2
    d = Path(sys.argv[2]) if len(sys.argv) > 2 else (
        Path(__file__).resolve().parents[2] / "pipelines" / "scrape" / "hc")
    live = [d / f"{n}.db" for n in NAMES]
    saved = [d / f"{n}.snapshot.db" for n in NAMES]

    if sys.argv[1] == "save":
        if any(p.exists() for p in saved):
            print(f"REFUSED: a snapshot already exists in {d}. Run 'restore' first.")
            return 1
        for src, dst in zip(live, saved):
            copy(src, dst)
        print(f"saved snapshot of {len(live)} tracker DBs in {d}")
    else:
        if not all(p.exists() for p in saved):
            print(f"REFUSED: no complete snapshot in {d}. Nothing changed.")
            return 1
        for src, dst in zip(saved, live):
            copy(src, dst)
        for p in saved:
            p.unlink()
        print(f"restored {len(live)} tracker DBs in {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
