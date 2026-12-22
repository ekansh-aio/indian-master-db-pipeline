"""
ADLS inventory management for all collections.

Each partition (year or state/year) can have:
  - _inventory.json     : list of files in that partition
  - _inventory_es.json  : list of doc_ids already uploaded to ES

Judgment pipelines (HC/SC) store relative paths in _inventory.json so files in
different bench/court subdirs with the same basename stay distinct.

Delta computation:
  delta1 = files in app/ but not yet in processed/ (need chunking)
  delta2 = files in processed/ but not yet in ES (need ES upload)
"""

import json
import logging
from typing import Optional, Set, Tuple

from azure.core.exceptions import ResourceNotFoundError

from core.adls_paths import get_es_inventory_path, get_inventory_path, get_processed_path

log = logging.getLogger(__name__)

INVENTORY_FILENAME = "_inventory.json"
ES_INVENTORY_FILENAME = "_inventory_es.json"


# ---------------------------------------------------------------------------
# Load / save inventory
# ---------------------------------------------------------------------------


def load_inventory(fetcher, inv_path: str) -> set:
    """Read an _inventory.json or _inventory_es.json from ADLS.

    Returns set of filename basenames (for _inventory.json) or doc_ids
    (for _inventory_es.json). Empty set if missing or corrupt.
    """
    try:
        inv = fetcher.read_json_file(inv_path)
        if inv and "files" in inv:
            return set(inv["files"])
    except Exception:
        pass
    return set()


def save_inventory(
    uploader,
    inv_path: str,
    files_set: set,
    collection: str,
    year: int,
    year_dir: str,
) -> None:
    """Write _inventory.json to ADLS for a partition."""
    if not files_set:
        log.warning("  Empty files set — skipping _inventory.json write for %s", year_dir)
        return
    payload = json.dumps({
        "collection": collection,
        "year": year,
        "path": year_dir,
        "files": sorted(files_set),
        "file_count": len(files_set),
    }, ensure_ascii=False).encode("utf-8")
    try:
        fc = uploader.file_system_client.get_file_client(inv_path)
        fc.upload_data(payload, overwrite=True)
        log.info("  Saved _inventory.json for %s year %d (%d files)", collection, year, len(files_set))
    except Exception as e:
        log.error("  Failed to save _inventory.json for %s year %d: %s", collection, year, e)


def read_inventory(fs, inv_path: str) -> Optional[list]:
    """Read an inventory file list through an ADLS FileSystemClient.

    Returns None only when the file does not exist. Raises ValueError when it is
    corrupt, and lets storage errors propagate: callers that write must not
    mistake "could not read" for "empty".
    """
    try:
        raw = fs.get_file_client(inv_path).download_file().readall()
    except ResourceNotFoundError:
        return None
    inv = json.loads(raw)  # JSONDecodeError is a ValueError
    if not isinstance(inv, dict) or not isinstance(inv.get("files"), list):
        raise ValueError("no files list")
    return inv["files"]


def merge_inventory_fs(
    fs,
    inv_path: str,
    new_files: Set[str],
    collection: str,
    year,
    year_dir: str,
    replace_corrupt: bool = False,
) -> int:
    """Union new_files into an existing _inventory.json and write it back.

    Producer-side counterpart to save_inventory: the writers (scraper / S3
    ingest) own a raw ADLS FileSystemClient rather than an ADLSUploader, and
    must not clobber files an earlier run put in the partition. Stage B trusts
    _inventory.json when it exists, so a producer that uploads docs without
    merging them in leaves them invisible to the rest of the pipeline.

    If the existing inventory cannot be read, nothing is written (unless it is
    corrupt and replace_corrupt is set). A bare file name is dropped once the
    same file is listed with its court/bench path.

    Returns the total file count written (0 if nothing was written).
    """
    if not new_files:
        return 0

    try:
        existing = set(read_inventory(fs, inv_path) or [])
    except ValueError as e:
        if not replace_corrupt:
            log.warning("  inventory %s is corrupt (%s), left unchanged", inv_path, e)
            return 0
        log.warning("  inventory %s is corrupt (%s), replacing it", inv_path, e)
        existing = set()
    except Exception as e:
        log.warning("  inventory %s could not be read (%s), left unchanged", inv_path, e)
        return 0

    merged = existing | set(new_files)
    pathed = {f.rsplit("/", 1)[-1] for f in merged if "/" in f}
    merged = {f for f in merged if "/" in f or f not in pathed}
    payload = json.dumps({
        "collection": collection,
        "year": year,
        "path": year_dir,
        "files": sorted(merged),
        "file_count": len(merged),
    }, ensure_ascii=False).encode("utf-8")
    try:
        fs.get_file_client(inv_path).upload_data(payload, overwrite=True)
        log.info("  inventory %s year=%s: %d files (+%d new) -> %s",
                 collection, year, len(merged), len(merged - existing), inv_path)
        return len(merged)
    except Exception as e:
        log.warning("  inventory %s year=%s write failed: %s", collection, year, e)
        return 0


# ---------------------------------------------------------------------------
# ES inventory
# ---------------------------------------------------------------------------


def upload_inventory_es(
    fetcher,
    collection: str,
    year: Optional[int],
    done_ids: set,
    state: Optional[str] = None,
) -> None:
    """Write _inventory_es.json to ADLS — tracks which doc_ids are in ES."""
    if not done_ids:
        year_label = year if year is not None else "N/A"
        log.info("  %s year %s: no uploaded docs — skipping _inventory_es.json", collection, year_label)
        return
    es_inv_path = get_es_inventory_path(collection, year, state)
    payload = json.dumps({
        "collection": collection,
        "year": year,
        "path": es_inv_path,
        "files": sorted(done_ids),
        "file_count": len(done_ids),
    }, ensure_ascii=False).encode("utf-8")
    try:
        fc = fetcher.file_system_client.get_file_client(es_inv_path)
        fc.upload_data(payload, overwrite=True)
        year_label = year if year is not None else "N/A"
        log.info("  Uploaded _inventory_es.json for %s year %s (%d docs) → %s",
                 collection, year_label, len(done_ids), es_inv_path)
    except Exception as e:
        year_label = year if year is not None else "N/A"
        log.error("  Failed to upload _inventory_es.json for %s year %s: %s", collection, year_label, e)


# ---------------------------------------------------------------------------
# Delta computation
# ---------------------------------------------------------------------------


def compute_deltas(
    app_files: set,
    proc_files: set,
    es_files: set,
    collection: str,
    year: Optional[int] = None,
) -> Tuple[set, set]:
    """Compute the two deltas for incremental processing.

    For HC/SC, app_files and proc_files must both use matching relative paths
    from the year root (for example court=X/bench=Y/doc.json). This avoids
    collisions across bench directories and keeps resume accurate.
    """
    if collection in ("hc", "sc"):
        def app_to_proc(bn):
            return bn.replace(".json", "_all_chunks.json")

        def proc_to_doc_id(bn):
            return bn.rsplit("/", 1)[-1].replace("_all_chunks.json", "")
    else:
        def app_to_proc(bn):
            return bn  # acts use the same filename

        def proc_to_doc_id(bn):
            return bn.replace(".json", "")

    delta1 = {f for f in app_files if app_to_proc(f) not in proc_files}
    delta2 = {f for f in proc_files if proc_to_doc_id(f) not in es_files}

    return delta1, delta2
