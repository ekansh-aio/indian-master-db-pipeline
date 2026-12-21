"""
Central Acts Pipeline — scrape → process (PDF→chunks→embed→ADLS) → ES upload.

Single command, end-to-end. Can also run individual stages.

Usage:
    # Full pipeline (scrape if metadata missing, then process, then ES):
    python pipelines/scrape/central_acts/run.py

    # Specific stage:
    python pipelines/scrape/central_acts/run.py --stage scrape
    python pipelines/scrape/central_acts/run.py --stage process
    python pipelines/scrape/central_acts/run.py --stage es

    # Force reprocess (ignore progress):
    python pipelines/scrape/central_acts/run.py --stage process --no-resume

    # Rebuild into a new ES index (the live one is not touched):
    python pipelines/scrape/central_acts/run.py --stage es --recreate-index

Environment:
    ADLS_ACCOUNT_NAME / ADLS_ACCOUNT_KEY / ADLS_CONTAINER_NAME
    ES_URL / ES_API_KEY (or ES_USER/ES_PASS)
    EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE, ...
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from dotenv import load_dotenv
load_dotenv()

logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logging.getLogger("azure.storage").setLevel(logging.WARNING)
logging.getLogger("elasticsearch").setLevel(logging.WARNING)

from config import LOGGING_CONFIG, ADLS_CONFIG, validate_config
from core.adls_fetcher import ADLSFetcher
from core.acts_es import report_rebuild, target_index, upload_acts
from core.elasticsearch_client import build_es_client, es_call
from core.adls_paths import get_processed_root, get_es_index, get_schema_path
from core.inventory import upload_inventory_es

COLLECTION = "central_acts"
log = logging.getLogger(__name__)

ADLS_BASE_PATH = get_processed_root(COLLECTION)
INDEX_NAME = get_es_index(COLLECTION)
SCHEMA_PATH = get_schema_path(COLLECTION)

METADATA_FIELDS = [
    "doc_id", "act_name", "act_number", "year", "jurisdiction",
    "pdf_url", "pdf_exists", "handle_id", "source",
]

BOOL_FIELDS = ["pdf_exists"]


# ---------------------------------------------------------------------------
# ES upload (reads from ADLS processed/, uploads to ES; see core/acts_es.py)
# ---------------------------------------------------------------------------

def _to_parent(path: str, doc: Dict) -> Dict:
    """The ES document for one processed/ act."""
    parent = {k: doc[k] for k in METADATA_FIELDS if k in doc}
    for bf in BOOL_FIELDS:
        if isinstance(parent.get(bf), str):
            parent[bf] = parent[bf].strip().lower() == "true"
    if isinstance(doc.get("year"), str) and doc["year"].strip().isdigit():
        parent["year"] = int(doc["year"])
    parent["chunks"] = doc.get("chunks", [])
    return parent


def run_es_stage(
    fetcher: ADLSFetcher,
    recreate_index: bool = False,
    no_resume: bool = False,
) -> Dict:
    log.info("=" * 60)
    log.info("CENTRAL ACTS — ES upload stage")
    log.info("=" * 60)

    by_year: Dict[int, List[str]] = {}
    for fp in fetcher.list_files_iter(path=ADLS_BASE_PATH, pattern="*.json", recursive=True):
        path = Path(fp)   # processed/central_acts/{year}/{doc_id}.json
        if not path.name.startswith("_") and path.parent.name.isdigit():
            by_year.setdefault(int(path.parent.name), []).append(fp)
    if not by_year:
        log.info("No processed docs found in ADLS at %s", ADLS_BASE_PATH)
        return {"uploaded": 0, "errors": 0}

    es = build_es_client()
    index = target_index(es, INDEX_NAME, SCHEMA_PATH, rebuild=recreate_index)
    uploaded = errors = 0
    for year in sorted(by_year):
        log.info("Year %d: %d processed docs", year, len(by_year[year]))
        ok, errs, held = upload_acts(
            es, index, by_year[year], fetcher, _to_parent, force=no_resume,
            buffer=int(os.getenv("PIPELINE_BUFFER_SIZE", "500")),
            workers=int(os.getenv("IO_WORKERS", "32")))
        uploaded += ok
        errors += errs
        if ok and index == INDEX_NAME:   # the inventory describes the live index
            upload_inventory_es(fetcher, COLLECTION, year, held)

    es_call("refresh", lambda: es.indices.refresh(index=index))
    count = es_call("count", lambda: es.count(index=index))["count"]
    log.info("Total docs in ES index '%s': %d", index, count)
    report_rebuild(es, INDEX_NAME, index, errors)
    return {"uploaded": uploaded, "errors": errors, "index": index}


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Central Acts: scrape → process (PDF→chunks→ADLS) → ES upload"
    )
    ap.add_argument("--stage", choices=["all", "scrape", "process", "es"], default="all",
                    help="Pipeline stage to run (default: all)")
    ap.add_argument("--pdf-dir", default="central_acts_pdfs",
                    help="Local PDF/metadata directory (default: central_acts_pdfs)")
    ap.add_argument("--no-resume", action="store_true",
                    help="Reprocess (and re-upload) acts that are already stored")
    ap.add_argument("--no-gpu", action="store_true",
                    help="Process stage: run on the CPU")
    ap.add_argument("--recreate-index", action="store_true",
                    help="ES stage: build a new index beside the live one, which is never deleted")
    ap.add_argument("--metadata-only", action="store_true",
                    help="Scrape stage: only metadata, skip PDFs")
    args = ap.parse_args()

    fmt = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
    level = getattr(logging, LOGGING_CONFIG["level"].upper(), logging.INFO)
    logging.basicConfig(level=level, format=fmt,
                        handlers=[logging.StreamHandler()], force=True)

    validate_config()

    pdf_dir = Path(args.pdf_dir)
    problems: List[str] = []

    # Stage: scrape
    if args.stage in ("all", "scrape"):
        # Always run: it only fetches what is new or was missed last time.
        result = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "scrape.py"),
             "--output-dir", str(pdf_dir)] +
            (["--metadata-only"] if args.metadata_only else []),
            cwd=Path(__file__).resolve().parents[3],
        )
        if result.returncode != 0:
            log.error("Scrape incomplete (exit %d), continuing with what is there",
                      result.returncode)
            problems.append("scrape incomplete, see scrape_status.json")

    # Stage: process
    if args.stage in ("all", "process"):
        meta_path = pdf_dir / "metadata.jsonl"
        if not meta_path.exists():
            log.error("metadata.jsonl not found at %s — run scrape stage first", meta_path)
            sys.exit(1)

        log.info("Running process stage")
        process_args = [sys.executable, str(Path(__file__).parent / "process.py"),
                        "--pdf-dir", str(pdf_dir)]
        if args.no_resume:
            process_args.append("--no-resume")
        if args.no_gpu:
            process_args.append("--no-gpu")
        result = subprocess.run(process_args, cwd=Path(__file__).resolve().parents[3])
        if result.returncode != 0:
            log.error("Process failed (exit %d)", result.returncode)
            problems.append("some acts were not processed")

    # Stage: ES
    if args.stage in ("all", "es"):
        fetcher = ADLSFetcher(
            ADLS_CONFIG["account_name"], ADLS_CONFIG["account_key"],
            ADLS_CONFIG["container_name"],
        )
        stats = run_es_stage(fetcher, recreate_index=args.recreate_index,
                             no_resume=args.no_resume)
        if stats["errors"]:
            problems.append(f"{stats['errors']} acts not uploaded to ES")

    if problems:
        log.error("=== Central Acts finished with problems: %s. Run again. ===", "; ".join(problems))
        sys.exit(1)
    log.info("=== Central Acts pipeline complete ===")


if __name__ == "__main__":
    main()
