"""
Keeps the scraper's SQLite index and ADLS in step.

  ADLS -> DB   before judgments of a year are considered, the files already
               stored for that year (from this or any earlier pipeline) are
               imported, so they are not downloaded again.
  DB -> ADLS   partitions with new uploads get their _inventory.json merged,
               which is how Stage B (pipelines/process/hc.py) finds new docs.

Both directions fail closed: if ADLS cannot be read, nothing is assumed to be
absent and nothing is overwritten.
"""

import logging
import sqlite3
import threading
from dataclasses import dataclass

from azure.core.exceptions import ResourceNotFoundError

from core.inventory import INVENTORY_FILENAME, merge_inventory_fs, read_inventory
from pipelines.scrape.hc.tracker import (
    add_history, clear_dirty, dirty_years, is_synced, paths_for_year,
)

log = logging.getLogger("hc.scrape.index")

MASS_LOSS = 20   # this many files missing, and over half of the year: not believed


@dataclass
class Dataset:
    """One ADLS tree the scraper writes, and the DB that indexes it."""
    conn: sqlite3.Connection
    name: str            # tracker dataset name
    prefix: str          # ADLS root, e.g. "pdf/High_Court_Judgements"
    suffix: str          # ".pdf" or ".json"
    collection: str      # "collection" field of _inventory.json
    year_relative: bool  # inventory entries relative to the year dir (app/) or not (pdf/)
    year_dir: str = "year={year}"  # SC app/ uses bare "{year}" directories
    needs_court: bool = True       # HC paths must name a court= folder to be usable

    def root(self, year: int) -> str:
        return f"{self.prefix}/{self.year_dir.format(year=year)}"


class StorageIndex:
    def __init__(self, datasets: list[Dataset]):
        self.datasets = datasets
        self._lock = threading.Lock()

    # ── ADLS -> DB ─────────────────────────────────────────────────────────────

    def ensure_synced(self, fs, year: int, force: bool = False) -> None:
        """Import the year's existing files, once. Raises if ADLS cannot be read."""
        # Checked without the lock so a running inventory flush stalls nobody.
        if not force and all(is_synced(d.conn, d.name, year) for d in self.datasets):
            return
        with self._lock:
            for ds in self.datasets:
                if force or not is_synced(ds.conn, ds.name, year):
                    self._sync(fs, ds, year, scan=force)

    def _sync(self, fs, ds: Dataset, year: int, scan: bool) -> None:
        root = ds.root(year)
        # Read before the listing: a file uploaded during it must not look gone.
        known = paths_for_year(ds.conn, ds.name, year) if scan else []
        entries = None
        if not scan:
            try:
                entries = read_inventory(fs, f"{root}/{INVENTORY_FILENAME}")
            except ValueError as e:
                log.warning("  %s/%s is corrupt (%s), listing the folder instead",
                            root, INVENTORY_FILENAME, e)
        paths, source, sizes = [], "inventory", None
        if entries:
            paths = [e if e.startswith("year=") else f"year={year}/{e}"
                     for e in entries if e.endswith(ds.suffix)]
            # Bare file names (written by an old pipeline) don't say which court
            # folder a file is in, so they can't be used as an index.
            if ds.needs_court and any("court=" not in p for p in paths):
                log.info("  %s inventory has bare file names, listing the folder", root)
                entries = None
        if not entries:
            sizes, source = self._list(fs, ds, year), "listing"
            paths = list(sizes)
        gone = self._gone(ds, year, known, paths)
        count = add_history(ds.conn, ds.name, year, paths, source, gone, sizes)
        log.info("  index %s year=%d: %d existing files (from %s)",
                 ds.name, year, count, source)

    @staticmethod
    def _gone(ds: Dataset, year: int, known: list, listed: list) -> set[str]:
        """Indexed files a full listing no longer shows, so they are stored again."""
        gone = set(known) - set(listed)
        if len(gone) >= MASS_LOSS and len(gone) * 2 > len(known):
            # More likely a wrong container or a bad listing than a real deletion.
            log.error("  %s year=%d: %d of %d indexed files are not in ADLS; "
                      "index left unchanged, check the storage",
                      ds.name, year, len(gone), len(known))
            return set()
        if gone:
            log.warning("  %s year=%d: %d indexed files are gone from ADLS",
                        ds.name, year, len(gone))
        return gone

    @staticmethod
    def _list(fs, ds: Dataset, year: int) -> dict[str, int]:
        """{path: size} of the stored files."""
        root = ds.root(year)
        found = {}
        try:
            for item in fs.get_paths(path=root, recursive=True):
                if item.is_directory or not item.name.endswith(ds.suffix):
                    continue
                if item.name.rsplit("/", 1)[-1].startswith("_"):
                    continue
                if getattr(item, "content_length", None) == 0:
                    continue  # interrupted upload: not a stored document
                # The DB always keys paths by "year=Y/...", whatever ADLS calls the dir.
                found[f"year={year}/{item.name[len(root) + 1:]}"] = \
                    getattr(item, "content_length", None) or 0
        except ResourceNotFoundError:
            return {}  # nothing stored for this year yet
        return found

    # ── DB -> ADLS ─────────────────────────────────────────────────────────────

    def flush_inventories(self, fs) -> int:
        """Merge every out-of-date partition into its _inventory.json.

        Returns how many partitions could not be written; they stay flagged and
        are retried on the next flush, including by a later run.
        """
        failed = 0
        with self._lock:
            for ds in self.datasets:
                for year in dirty_years(ds.conn, ds.name):
                    root = ds.root(year)
                    try:
                        paths = paths_for_year(ds.conn, ds.name, year)
                        entries = ([p.split("/", 1)[1] for p in paths]
                                   if ds.year_relative else paths)
                        ok = merge_inventory_fs(
                            fs, f"{root}/{INVENTORY_FILENAME}", set(entries),
                            ds.collection, year, root,
                            # A corrupt inventory may only be replaced when the
                            # DB holds everything stored in the partition.
                            replace_corrupt=is_synced(ds.conn, ds.name, year),
                        ) > 0
                    except Exception as e:
                        # One unwritable partition must not hold up the others.
                        log.error("  inventory of %s not written: %s", root, e)
                        ok = False
                    if ok:
                        clear_dirty(ds.conn, ds.name, year, paths)
                    else:
                        failed += 1
        return failed
