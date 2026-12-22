"""
Scrape State Acts from India Code for one or more states/UTs, through its official API
(see core/indiacode_api.py).

Run:
  python pipeline/scrape_state_acts.py --states karnataka,delhi,maharashtra
  python pipeline/scrape_state_acts.py --all-states
  python pipeline/scrape_state_acts.py --states karnataka --metadata-only
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ADLS_CONFIG
from core.adls_fetcher import ADLSFetcher
from core.adls_paths import get_app_root, get_processed_root
from core.indiacode_api import AccessError, make_session, scrape_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# As the API names them
STATE_DISPLAY_NAMES = {
    "andaman_nicobar":              "Andaman and Nicobar Islands",
    "andhra_pradesh":               "Andhra Pradesh",
    "arunachal_pradesh":            "Arunachal Pradesh",
    "assam":                        "Assam",
    "bihar":                        "Bihar",
    "chandigarh":                   "Chandigarh",
    "chhattisgarh":                 "Chhattisgarh",
    "dadra_nagar_haveli_daman_diu": "Dadra and Nagar Haveli and Daman and Diu",
    "delhi":                        "Delhi",
    "goa":                          "Goa",
    "gujarat":                      "Gujarat",
    "haryana":                      "Haryana",
    "himachal_pradesh":             "Himachal Pradesh",
    "jammu_kashmir":                "Jammu and Kashmir",
    "jharkhand":                    "Jharkhand",
    "karnataka":                    "Karnataka",
    "kerala":                       "Kerala",
    "ladakh":                       "Ladakh",
    "lakshadweep":                  "Lakshadweep",
    "madhya_pradesh":               "Madhya Pradesh",
    "maharashtra":                  "Maharashtra",
    "manipur":                      "Manipur",
    "meghalaya":                    "Meghalaya",
    "mizoram":                      "Mizoram",
    "nagaland":                     "Nagaland",
    "odisha":                       "Odisha",
    "puducherry":                   "Puducherry",
    "punjab":                       "Punjab",
    "rajasthan":                    "Rajasthan",
    "sikkim":                       "Sikkim",
    "tamil_nadu":                   "Tamil Nadu",
    "telangana":                    "Telangana",
    "tripura":                      "Tripura",
    "uttarakhand":                  "Uttarakhand",
    "uttar_pradesh":                "Uttar Pradesh",
    "west_bengal":                  "West Bengal",
}

def main():
    ap = argparse.ArgumentParser(description="Scrape State Acts from the India Code API")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--states", help="Comma-separated state keys, e.g. karnataka,delhi")
    group.add_argument("--all-states", action="store_true", help="Scrape all 36 states/UTs")
    ap.add_argument("--pdf-dir", default="state_acts_pdfs",
                    help="Base output directory (default: state_acts_pdfs)")
    ap.add_argument("--metadata-only", action="store_true",
                    help="Only scrape metadata, skip PDF downloads")
    ap.add_argument("--pdfs-only", action="store_true",
                    help="Only download PDFs for acts already in metadata.jsonl")
    ap.add_argument("--start-offset", type=int, default=0,
                    help="Start pagination at this offset (single-state resume)")
    args = ap.parse_args()

    if args.all_states:
        states = list(STATE_DISPLAY_NAMES.keys())
    else:
        states = [s.strip() for s in args.states.split(",") if s.strip()]

    unknown = [s for s in states if s not in STATE_DISPLAY_NAMES]
    if unknown:
        log.error("Unknown state key(s): %s", ", ".join(unknown))
        log.error("Valid keys: %s", ", ".join(sorted(STATE_DISPLAY_NAMES.keys())))
        sys.exit(1)

    out_dir = Path(args.pdf_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        session = make_session()
        storage = ADLSFetcher(ADLS_CONFIG["account_name"], ADLS_CONFIG["account_key"],
                              ADLS_CONFIG["container_name"]).file_system_client
    except AccessError as e:
        log.error("%s", e)
        sys.exit(1)

    incomplete = []
    for i, state_key in enumerate(states):
        name = STATE_DISPLAY_NAMES[state_key]
        log.info("=" * 60)
        log.info("State: %s  out=%s", name, out_dir / state_key)
        try:
            complete = scrape_collection(
                session, name, out_dir / state_key, storage,
                f"{get_app_root('state_acts')}/state={state_key}",
                f"{get_processed_root('state_acts')}/state={state_key}",
                extra={"state": state_key, "state_display": name},
                metadata_only=args.metadata_only, pdfs_only=args.pdfs_only,
                start_offset=args.start_offset if len(states) == 1 else 0)
        except AccessError as e:      # the same key serves every state
            log.error("%s", e)
            sys.exit(1)
        except Exception as e:        # one state must not stop the ones after it
            log.error("%s: %s", name, e, exc_info=True)
            complete = False
        if not complete:
            incomplete.append(state_key)
        if i < len(states) - 1:
            log.info("Pausing 20s before next state …")
            time.sleep(20)

    log.info("=" * 60)
    log.info("All done. States processed: %d", len(states))
    if incomplete:
        log.error("States with acts missing: %s", ", ".join(incomplete))
        sys.exit(1)


if __name__ == "__main__":
    main()
