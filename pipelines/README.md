# pipelines/

Layout: `scrape/` (eCourts source), `process/` (app/ to ES stage for judgments),
`legacy/` (deprecated S3 pipeline, reference only;
its scripts refuse to run). See the root README for options, resume and failure handling.

## HC — High Court Judgments

### Stage A — eCourts to ADLS (`scrape/hc/run.py`)

Scrapes judgments from `judgments.ecourts.gov.in`, stores each PDF and builds the `app/`
document Stage B reads.

**Prerequisites:** scraper assets in `pipelines/scrape/hc/assets/` (`SCRAPER_REPO` or
`--scraper-repo` is only a fallback) and `pip install -r requirements.txt`.

```bash
# One court for a date range
python pipelines/scrape/hc/run.py --court 33~10 --start-date 2024-01-01 --end-date 2024-01-31

# All 25 courts, resuming from each court's saved cursor
python pipelines/scrape/hc/run.py --all-courts

# Progress and failures
python pipelines/scrape/hc/run.py --status

# Dry run
python pipelines/scrape/hc/run.py --court 33~10 --start-date 2024-01-01 --end-date 2024-01-07 --dry-run
```

**ADLS output:**
- `pdf/High_Court_Judgements/year={Y}/court={C}/bench={B}/{file}.pdf`
- `app/High_Court_Judgements/year={Y}/court={C}/bench={B}/{file}.json` (text + metadata)
- `_inventory.json` per year in both trees

**When a run fails on purpose (exit code 1, month not marked finished):**
- the portal returns fewer results than it announced, or no results without saying the month
  is empty;
- many judgments of a month fail: over 2% and at least 5, or all of them (at least 3). Parked
  judgments still count; scans waiting for OCR do not. This is what a portal page change looks
  like. Fix the scraper, then run with `--retry-dead`.

**Late judgments:** months that ended less than `SCRAPE_RECHECK_FOR_DAYS` (default 365) days ago
are searched again every `SCRAPE_RECHECK_EVERY_DAYS` (default 30).

**Stored error pages:** a stored "PDF" under 1 KB is opened, and if it is a portal error page it is
fetched again when its month is walked. Sizes are only known after a listing, so for old years run
`--court C --start-date Y-01-01 --end-date Y-12-31 --sync-index --rescan`.

**Files:**
```
scrape/hc/
  run.py            entry point: courts, date windows, retries
  downloader.py     CourtScraper: search, PDF download and checks, upload
  session.py        ECourtSession: portal session and requests
  pacer.py          one request rate and back-off for all workers
  tracker.py        SQLite: file index, cursors, finished months, failures, run lock
  storage_index.py  imports what ADLS already holds; writes inventories
  recover_text.py   makes missing app/ documents from the PDFs in ADLS
  scrape.db, upload_tracker.db   created on first run (gitignored)
```

### Recover missing text (`scrape/hc/recover_text.py`)

About 39 lakh PDFs of 2018, 2019 and 2023 to 2025 were stored without their `app/` document: the
text extraction of June 2026 stopped partway through each year. This tool makes those documents
from the PDFs already in ADLS. It does not contact the portal. It also fills in documents that exist
but have empty text (found in Bombay 2008), keeping their other fields; no other document is
overwritten.

```bash
# What is missing, per court
python pipelines/scrape/hc/recover_text.py --status --years 2018 2019 2023 2024 2025

# Trial on 50 PDFs of one court: stores nothing
python pipelines/scrape/hc/recover_text.py --years 2024 --court 9_13 --limit 50

# Store the documents. Safe to stop (Ctrl-C) and run again
python pipelines/scrape/hc/recover_text.py --years 2024 --court 9_13 --write
```

- `--years` takes a list of years, not a range.
- Title and judge stay empty, because they cannot be read reliably from the PDF.
- PDFs without usable text (scans, and broken fonts as in most Punjab & Haryana judgments) are
  listed in `pipeline_progress/hc_text_recovery.db` for OCR, and not written.
- Stored "PDFs" that are portal error pages are listed as `error_page`; the end of the run prints
  the scraper command that fetches them again.
- Exit code 1 means recoverable documents are still missing.
- Do not run it at the same time as the scraper or Stage B on the same year.

### Stage B — chunk + embed: ADLS to ES (`process/hc.py`)

```bash
python pipelines/process/hc.py --year-range 1950 2026   # full run
python pipelines/process/hc.py --stage chunk --year-range 2020 2026
python pipelines/process/hc.py --stage embed --year-range 2020 2026
python pipelines/process/hc.py --no-resume --year-range 2024 2026
python pipelines/process/hc.py --year-range 2024 2024 --no-gpu
```

**Data flow:**
ADLS `app/High_Court_Judgements/year={Y}/court={C}/bench={B}/{file}.json`
→ sentence split → encode → semantic chunk → role-classify
→ ADLS `processed/High_Court_Judgements/year={Y}/court={C}/bench={B}/{file}_all_chunks.json`
→ top-12 select → embed → ES `hc_judgements`

**Top-12 selection:** each chunk gets a role from the classifier in `final_model/`. The weights in
`config.py` (`ROLE_WEIGHTS`) decide how many of the 12 places each role gets, and
`doc_similarity` (cosine between the chunk and its judgment) decides which chunks of the role
take them. Files in `processed/` written from 14 June 2026 until this was repaired have a
`doc_similarity` of 0, so the earliest chunks of each role were taken.

## SC — Supreme Court Judgments

### Stage A — PDFs to ADLS (`scrape/sc/run.py`)

Takes PDFs from storage, a local folder or the SCR website (`--source mine`, implemented in
`scrape/sc/my_source.py`) and writes `pdf/` + `app/`. The website source re-solves the CAPTCHA
in batches of 20; a 5-minute cooldown after each batch overlaps pdf/text/JSON processing and
Stage B chunking of just that batch. All portal requests go through a pacer with jitter and short
breaks.
See [scrape/sc/README.md](scrape/sc/README.md).

```bash
python pipelines/scrape/sc/run.py --source adls-pdf --year-range 2025 2026 --dry-run
```

### Stage B — chunk + embed: ADLS to ES (`process/sc.py`)

```bash
python pipelines/process/sc.py --year-range 1950 2026
python pipelines/process/sc.py --stage chunk --year-range 2020 2026
```

**Data flow:** as for HC.
ADLS `app/Supreme_Court_Judgements/{Y}/{file}.json` → ... → ES `sc_judgements`

Note: SC uses bare year directories (`1950/`), not `year=1950/` like HC.
