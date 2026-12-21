"""
State Acts Pipeline — scrape → process (OCR→translate→chunks→embed→ADLS) → ES upload.

Single command, end-to-end. GPU queue scheduler distributes states across GPUs.

Usage:
    # Full pipeline for specific states:
    python pipelines/scrape/state_acts/run.py --states karnataka,delhi,maharashtra,haryana

    # Full pipeline for all 36 states/UTs:
    python pipelines/scrape/state_acts/run.py --all-states

    # Specific stage:
    python pipelines/scrape/state_acts/run.py --stage scrape --all-states
    python pipelines/scrape/state_acts/run.py --stage process --states karnataka,delhi
    python pipelines/scrape/state_acts/run.py --stage process --all-states --gpu-workers 8
    python pipelines/scrape/state_acts/run.py --stage es --all-states

    # GPU queue scheduler with custom worker count:
    python pipelines/scrape/state_acts/run.py --stage process --all-states --gpu-workers 4

    # Force reprocess:
    python pipelines/scrape/state_acts/run.py --stage process --states karnataka --no-resume

    # Rebuild into a new ES index (the live one is not touched):
    python pipelines/scrape/state_acts/run.py --stage es --all-states --recreate-index

Environment:
    ADLS_ACCOUNT_NAME / ADLS_ACCOUNT_KEY / ADLS_CONTAINER_NAME
    ES_URL / ES_API_KEY (or ES_USER/ES_PASS)
    EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE, PROCESS_WORKERS, ...
"""

import argparse
import logging
import os
import subprocess
import sys
import threading
import time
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

COLLECTION = "state_acts"
log = logging.getLogger(__name__)

ADLS_BASE_PATH = get_processed_root(COLLECTION)
INDEX_NAME = get_es_index(COLLECTION)
SCHEMA_PATH = get_schema_path(COLLECTION)

# All 36 states/UTs sorted alphabetically
ALL_STATES = [
    "andaman_nicobar", "andhra_pradesh", "arunachal_pradesh", "assam",
    "bihar", "chandigarh", "chhattisgarh",
    "dadra_nagar_haveli_daman_diu", "delhi",
    "goa", "gujarat",
    "haryana", "himachal_pradesh",
    "jammu_kashmir", "jharkhand",
    "karnataka", "kerala",
    "ladakh", "lakshadweep",
    "madhya_pradesh", "maharashtra", "manipur", "meghalaya", "mizoram",
    "nagaland",
    "odisha",
    "puducherry", "punjab",
    "rajasthan",
    "sikkim",
    "tamil_nadu", "telangana", "tripura",
    "uttarakhand", "uttar_pradesh",
    "west_bengal",
]

METADATA_FIELDS = [
    "doc_id", "act_name", "act_number", "year", "state", "state_display",
    "jurisdiction", "source", "source_url", "handle_id", "pdf_url",
    "pdf_exists", "pdf_file_size_bytes", "language_original",
    "language_confidence", "ocr_applied", "ocr_page_count", "total_page_count",
    "_is_translated", "total_chars", "total_chunks", "scrape_timestamp",
    "processed_at",
]

BOOL_FIELDS = ["pdf_exists", "ocr_applied", "_is_translated"]


# ---------------------------------------------------------------------------
# ES upload (reads from ADLS processed/, uploads to ES; see core/acts_es.py)
# ---------------------------------------------------------------------------

def _to_parent(path: str, doc: Dict) -> Dict:
    """The ES document for one processed/ act."""
    parent = {k: doc[k] for k in METADATA_FIELDS if k in doc}
    for bf in BOOL_FIELDS:
        if isinstance(parent.get(bf), str):
            parent[bf] = parent[bf].strip().lower() == "true"
    parent["chunks"] = doc.get("chunks", [])
    return parent


def run_es_stage(
    fetcher: ADLSFetcher,
    states: List[str],
    recreate_index: bool = False,
    no_resume: bool = False,
) -> Dict:
    log.info("=" * 60)
    log.info("STATE ACTS — ES upload stage (%d states)", len(states))
    if recreate_index and set(ALL_STATES) - set(states):
        # The new index would lack the other states and must not replace the live one.
        raise ValueError("--recreate-index needs --all-states")

    es = build_es_client()
    index = target_index(es, INDEX_NAME, SCHEMA_PATH, rebuild=recreate_index)
    uploaded = errors = 0
    for state in states:
        root = f"{ADLS_BASE_PATH}/state={state}"
        try:
            paths = [fp for fp in fetcher.list_files_iter(
                         path=root, pattern="*.json", recursive=True)
                     if not Path(fp).name.startswith("_")]
        except Exception as e:
            log.error("  State %s: cannot list %s: %s", state, root, e)
            errors += 1
            continue
        log.info("  State %s: %d processed docs", state, len(paths))
        if not paths:
            continue
        ok, errs, held = upload_acts(
            es, index, paths, fetcher, _to_parent, force=no_resume,
            buffer=int(os.getenv("PIPELINE_BUFFER_SIZE", "200")),
            workers=int(os.getenv("IO_WORKERS", "32")))
        uploaded += ok
        errors += errs
        if ok and index == INDEX_NAME:   # the inventory describes the live index
            upload_inventory_es(fetcher, COLLECTION, None, held, state=state)

    es_call("refresh", lambda: es.indices.refresh(index=index))
    count = es_call("count", lambda: es.count(index=index))["count"]
    log.info("Total docs in ES index '%s': %d", index, count)
    report_rebuild(es, INDEX_NAME, index, errors)
    return {"uploaded": uploaded, "errors": errors, "index": index}


# ---------------------------------------------------------------------------
# GPU queue scheduler
# ---------------------------------------------------------------------------

def run_process_stage(
    states: List[str],
    pdf_dir: str,
    gpu_workers: int = 8,
    no_resume: bool = False,
    no_upload: bool = False,
    no_gpu: bool = False,
) -> List[str]:
    """Run process_state_acts.py for each state, distributing across GPUs.

    States are assigned round-robin to GPU workers. Each GPU processes
    one state at a time; when it finishes, the next queued state starts.
    Returns one line per state that failed.
    """
    import subprocess

    if no_gpu:
        gpu_workers = 1  # one state at a time on the CPU

    log.info("=" * 60)
    log.info("STATE ACTS — Process stage (%d states, %d GPU workers)",
             len(states), gpu_workers)
    log.info("=" * 60)

    if gpu_workers < 1:
        log.error("gpu-workers must be >= 1")
        sys.exit(1)

    time_start = time.time()

    # Build round-robin queue assignments
    gpu_queues: Dict[int, List[str]] = {g: [] for g in range(gpu_workers)}
    for i, state in enumerate(states):
        gpu_queues[i % gpu_workers].append(state)

    log.info("GPU queue assignments:")
    for gpu, q in gpu_queues.items():
        log.info("  GPU %d: %s", gpu, ", ".join(q) if q else "(none)")

    process_script = str(Path(__file__).parent / "process.py")
    cwd = Path(__file__).resolve().parents[3]

    results: Dict[int, List[Dict]] = {g: [] for g in range(gpu_workers)}
    errors: List[str] = []
    lock = threading.Lock()

    def _worker_fn(gpu: int):
        queue = gpu_queues[gpu]
        for state in queue:
            log.info("[GPU %d] Starting state: %s", gpu, state)
            t0 = time.time()
            cmd = [
                sys.executable, process_script,
                "--states", state,
                "--pdf-dir", pdf_dir,
                "--workers", "4",
                "--stream",
                "--stream-idle-secs", "900",
            ]
            if no_resume:
                cmd.append("--no-resume")
            if no_upload:
                cmd.append("--no-upload")
            if no_gpu:
                cmd.append("--no-gpu")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)

            try:
                result = subprocess.run(
                    cmd, cwd=cwd, env=env,
                    capture_output=True, text=True, timeout=86400,
                )
                elapsed = time.time() - t0
                if result.returncode == 0:
                    log.info("[GPU %d] State %s done in %.0fs", gpu, state, elapsed)
                    for line in (result.stderr or "").splitlines():
                        if "ALL DONE" in line:  # counts, including deferred acts
                            log.info("[GPU %d] %s: %s", gpu, state, line)
                    with lock:
                        results[gpu].append({
                            "state": state, "status": "ok",
                            "elapsed_s": round(elapsed, 1),
                        })
                else:
                    log.error("[GPU %d] State %s FAILED (exit %d) in %.0fs",
                              gpu, state, result.returncode, elapsed)
                    log.error("  stdout: %s", result.stdout[-500:] if result.stdout else "")
                    log.error("  stderr: %s", result.stderr[-500:] if result.stderr else "")
                    with lock:
                        results[gpu].append({
                            "state": state, "status": "failed",
                            "exit_code": result.returncode,
                            "elapsed_s": round(elapsed, 1),
                        })
                        errors.append(f"GPU {gpu}, state {state}: exit {result.returncode}")
            except subprocess.TimeoutExpired:
                log.error("[GPU %d] State %s TIMEOUT after 24h", gpu, state)
                with lock:
                    results[gpu].append({
                        "state": state, "status": "timeout",
                    })
                    errors.append(f"GPU {gpu}, state {state}: timeout")
            except Exception as e:
                log.error("[GPU %d] State %s error: %s", gpu, state, e)
                with lock:
                    results[gpu].append({
                        "state": state, "status": "error",
                        "error": str(e),
                    })
                    errors.append(f"GPU {gpu}, state {state}: {e}")

    threads = []
    for gpu in range(gpu_workers):
        if gpu_queues[gpu]:
            t = threading.Thread(target=_worker_fn, args=(gpu,), daemon=True)
            t.start()
            threads.append(t)

    for t in threads:
        t.join()

    log.info("=" * 60)
    log.info("STATE ACTS — Process stage complete")
    ok_count = sum(1 for rlist in results.values() for r in rlist if r["status"] == "ok")
    fail_count = sum(1 for rlist in results.values() for r in rlist if r["status"] != "ok")
    total_elapsed = time.time() - time_start
    log.info("Results: ok=%d failed=%d", ok_count, fail_count)
    for gpu in range(gpu_workers):
        for r in results[gpu]:
            log.info("  GPU %d | %s | %.0fs | %s",
                     gpu, r["state"], r.get("elapsed_s", 0), r["status"])
    if errors:
        log.warning("Errors:")
        for e in errors:
            log.warning("  %s", e)
    return errors


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def resolve_states(states_arg: str, all_states: bool) -> List[str]:
    if all_states:
        return list(ALL_STATES)
    if states_arg:
        return [s.strip() for s in states_arg.split(",") if s.strip()]
    return []


def main():
    ap = argparse.ArgumentParser(
        description="State Acts: scrape → process (OCR→translate→chunks→ADLS) → ES upload"
    )
    ap.add_argument("--stage", choices=["all", "scrape", "process", "es"], default="all",
                    help="Pipeline stage to run (default: all)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--states", help="Comma-separated state keys, e.g. karnataka,delhi")
    group.add_argument("--all-states", action="store_true", help="Process all 36 states/UTs")
    ap.add_argument("--pdf-dir", default="state_acts_pdfs",
                    help="Local PDF/metadata directory (default: state_acts_pdfs)")
    ap.add_argument("--gpu-workers", type=int, default=8,
                    help="Number of GPU workers for parallel processing (default: 8)")
    ap.add_argument("--no-resume", action="store_true",
                    help="Reprocess (and re-upload) acts that are already stored")
    ap.add_argument("--no-gpu", action="store_true",
                    help="Process stage: run on the CPU, one state at a time")
    ap.add_argument("--no-upload", action="store_true",
                    help="Process stage: skip ADLS upload (OCR+translate+chunks only)")
    ap.add_argument("--recreate-index", action="store_true",
                    help="ES stage: build a new index beside the live one, which is never deleted "
                         "(needs --all-states)")
    ap.add_argument("--metadata-only", action="store_true",
                    help="Scrape stage: only metadata, skip PDFs")
    args = ap.parse_args()

    fmt = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
    level = getattr(logging, LOGGING_CONFIG["level"].upper(), logging.INFO)
    logging.basicConfig(level=level, format=fmt,
                        handlers=[logging.StreamHandler()], force=True)

    validate_config()

    states = resolve_states(args.states, args.all_states)
    if not states:
        log.error("Specify --states or --all-states")
        sys.exit(1)

    pdf_dir = Path(args.pdf_dir)
    problems: List[str] = []
    if args.recreate_index and not args.all_states:
        log.error("--recreate-index needs --all-states")
        sys.exit(1)

    # Stage: scrape
    if args.stage in ("all", "scrape"):
        # Always run: it only fetches what is new or was missed last time.
        result = subprocess.run(
            [sys.executable, str(Path(__file__).parent / "scrape.py"),
             "--states", ",".join(states),
             "--pdf-dir", str(pdf_dir)] +
            (["--metadata-only"] if args.metadata_only else []),
            cwd=Path(__file__).resolve().parents[3],
        )
        if result.returncode != 0:
            log.error("Scrape incomplete (exit %d), continuing with what is there",
                      result.returncode)
            problems.append("scrape incomplete, see each state's scrape_status.json")

    # Stage: process
    if args.stage in ("all", "process"):
        problems += run_process_stage(
            states=states,
            pdf_dir=str(pdf_dir),
            gpu_workers=args.gpu_workers,
            no_resume=args.no_resume,
            no_upload=args.no_upload,
            no_gpu=args.no_gpu,
        )

    # Stage: ES
    if args.stage in ("all", "es"):
        fetcher = ADLSFetcher(
            ADLS_CONFIG["account_name"], ADLS_CONFIG["account_key"],
            ADLS_CONFIG["container_name"],
        )
        stats = run_es_stage(
            fetcher=fetcher,
            states=states,
            recreate_index=args.recreate_index,
            no_resume=args.no_resume,
        )
        if stats["errors"]:
            problems.append(f"{stats['errors']} acts not uploaded to ES")

    if problems:
        log.error("=== State Acts finished with problems: %s. Run again. ===", "; ".join(problems))
        sys.exit(1)
    log.info("=== State Acts pipeline complete ===")


if __name__ == "__main__":
    main()
