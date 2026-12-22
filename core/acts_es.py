"""
Acts: processed/ documents -> Elasticsearch, shared by Central and State Acts.

The acts indexes serve the product, so nothing here deletes an index or a document:
  - What still has to be uploaded is decided by asking the index itself. Inventories and
    local progress files can outlive the index they describe, so they are not trusted.
  - A rebuild fills a new index next to the live one and leaves the live one alone.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from core.elasticsearch_client import (
    bulk_mget_exists, bulk_upload_with_retry, ensure_index, es_call,
)

log = logging.getLogger(__name__)

LOOKUP_BATCH = 500


def target_index(es, live: str, schema: str, rebuild: bool) -> str:
    """The index to fill: the live one, or for a rebuild a new one beside it."""
    name = live
    if rebuild and es_call("index check", lambda: es.indices.exists(index=live)):
        name = f"{live}_rebuild_{time.strftime('%Y%m%d%H%M%S')}"
        log.info("Rebuilding into the new index '%s'; '%s' is not touched", name, live)
    ensure_index(es, name, schema, recreate=False)
    return name


def report_rebuild(es, live: str, name: str, errors: int) -> None:
    """Compare a rebuilt index with the live one. Switching over is left to a person."""
    if name == live:
        return
    counts = {}
    for index in (live, name):
        es_call("refresh", lambda: es.indices.refresh(index=index))
        counts[index] = es_call("count", lambda: es.count(index=index))["count"]
    log.info("Live index '%s': %d documents. Rebuilt index '%s': %d documents.",
             live, counts[live], name, counts[name])
    if errors or counts[name] < counts[live]:
        log.error("The rebuilt index is NOT complete. Do not switch to it.")
    else:
        log.info("The rebuilt index is ready. The live index is still the one in use.")


def upload_acts(es, index: str, paths: List[str], fetcher,
                to_parent: Callable[[str, Dict], Dict], *, force: bool = False,
                buffer: int = 500, workers: int = 32) -> Tuple[int, int, set]:
    """Upload the documents at `paths` that the index lacks (all of them with force).

    Returns (uploaded, errors, IDs the index now holds). A document that cannot be read
    or built counts as an error; it is not in the index, so the next run tries it again.
    """
    by_id = {Path(p).stem: p for p in paths}
    ids = sorted(by_id)
    held: set = set()
    if not force:
        for i in range(0, len(ids), LOOKUP_BATCH):
            held |= bulk_mget_exists(es, index, ids[i:i + LOOKUP_BATCH])
    pending = [i for i in ids if i not in held]
    if not pending:
        return 0, 0, held
    log.info("  %d docs to upload to '%s' (%d already there)", len(pending), index, len(held))

    def load(doc_id: str):
        try:
            doc = fetcher.read_json_file(by_id[doc_id])
            if not isinstance(doc, dict) or not doc.get("doc_id"):
                raise ValueError("not an act document")
            return to_parent(by_id[doc_id], doc)
        except Exception as e:
            log.error("  cannot read %s: %s", by_id[doc_id], e)
            return None

    uploaded = errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(pending), buffer):
            docs = list(pool.map(load, pending[i:i + buffer]))
            good = [d for d in docs if d is not None]
            errors += len(docs) - len(good)
            if not good:
                continue
            ok, failed, failed_ids = bulk_upload_with_retry(es, index, good)
            uploaded += ok
            errors += failed
            held |= {d["doc_id"] for d in good} - failed_ids
            log.info("  Batch uploaded=%d errors=%d", ok, failed)
    return uploaded, errors, held
