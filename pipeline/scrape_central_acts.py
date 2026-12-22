"""
Scrape Central Acts from India Code, through its official API (see core/indiacode_api.py).

Run:    python pipeline/scrape_central_acts.py [--output-dir central_acts_pdfs]
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ADLS_CONFIG
from core.adls_fetcher import ADLSFetcher
from core.adls_paths import get_app_root, get_processed_root
from core.indiacode_api import CENTRAL, AccessError, make_session, scrape_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description="Scrape Central Acts from the India Code API")
    ap.add_argument("--output-dir", default="central_acts_pdfs",
                    help="Directory for PDFs and metadata.jsonl (default: central_acts_pdfs)")
    ap.add_argument("--metadata-only", action="store_true",
                    help="Only scrape metadata, skip PDF downloads (fast first pass)")
    ap.add_argument("--pdfs-only", action="store_true",
                    help="Only download PDFs for acts already in metadata.jsonl")
    ap.add_argument("--start-offset", type=int, default=0,
                    help="Start pagination at this offset (for manual resume)")
    args = ap.parse_args()

    try:
        session = make_session()
        storage = ADLSFetcher(ADLS_CONFIG["account_name"], ADLS_CONFIG["account_key"],
                              ADLS_CONFIG["container_name"]).file_system_client
        complete = scrape_collection(
            session, CENTRAL, Path(args.output_dir), storage,
            get_app_root("central_acts"), get_processed_root("central_acts"),
            metadata_only=args.metadata_only, pdfs_only=args.pdfs_only,
            start_offset=args.start_offset)
    except AccessError as e:
        log.error("%s", e)
        sys.exit(1)
    if not complete:
        sys.exit(1)


if __name__ == "__main__":
    main()
