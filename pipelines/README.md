# pipelines/

Layout: `scrape/` (eCourts / indiacode source), `process/` (app/ to ES stage for judgments),
`legal_dictionary/` (one-time migration), `legacy/` (deprecated S3 pipeline, reference only;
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

**Files:**
```
scrape/hc/
  run.py            entry point: courts, date windows, retries
  downloader.py     CourtScraper: search, PDF download and checks, upload
  session.py        ECourtSession: portal session and requests
  pacer.py          one request rate and back-off for all workers
  tracker.py        SQLite: file index, cursors, finished months, failures, run lock
  storage_index.py  imports what ADLS already holds; writes inventories
  scrape.db, upload_tracker.db   created on first run (gitignored)
```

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

## Acts: scraping and the live indexes

**The scrapers need an API key.** India Code moved to `indiacode.gov.in` in July 2026. Its terms
forbid automated access without written permission, so the scrapers use its official API on API
Setu (`core/indiacode_api.py`). Without a key they stop before asking for anything. To get one
(guide: `indiacode.gov.in/info/api-access`):

1. Ask the Legislative Department, Ministry of Law and Justice, for an authorisation letter for
   the IndiaCode APIs. Describe the real use, including commercial use and storing the acts: the
   site's copyright policy requires permission for both.
2. Create an account on `apisetu.gov.in`, choose Consume APIs, then "APIs on API Setu", and
   describe the use case.
3. Subscribe to all 15 IndiaCode APIs of the Legislative Department and upload the letter.
4. After approval, create a key and put `APISETU_CLIENT_ID` and `APISETU_API_KEY` in `.env`.

One question to ask the department: the documented calls do not say which PDF belongs to an act.
The scraper asks for it with DSpace's `embed=bundles/bitstreams`, and stops with a clear message if
API Setu does not support that.

The scraper has been tested against a fake API only (API Setu has no sandbox for IndiaCode yet). Start with
`scrape.py --states goa --metadata-only` and check `scrape_status.json`.

**Act IDs.** The new site gave every act a new ID. The scraper reads the metadata of the acts in
ADLS and keeps the old ID of each act it recognises by number, year, title and PDF name; the PDFs
of acts already processed are not downloaded. When it is unclear whether an act is new, the act is
not saved but listed under `needs_review`. Decide in `review.json` in the output folder:
`{"123456789/600002": "new"}` saves it, `"same"` leaves it out.

- Every scrape writes `scrape_status.json` beside `metadata.jsonl`: `complete`, and each list page,
  act and PDF it could not get. An incomplete scrape exits with code 1.
- Run the scrape again to fill the gaps. Acts already listed in `metadata.jsonl` are not fetched
  again; new acts and missing PDFs are.
- The ES stage uploads whatever the index lacks, by asking the index itself. Acts it could not
  read or upload are counted, and `run.py` then exits with code 1.
- **The live indexes are never deleted.** `--recreate-index` fills a new index,
  `<name>_rebuild_<time>`, and compares it with the live one. Pointing the product at it is a
  manual step. For State Acts it needs `--all-states`.

## Central Acts

```bash
python pipelines/scrape/central_acts/run.py                     # full: scrape + process + ES
python pipelines/scrape/central_acts/run.py --stage scrape
python pipelines/scrape/central_acts/run.py --stage process
python pipelines/scrape/central_acts/run.py --stage process --no-gpu
python pipelines/scrape/central_acts/run.py --stage es
python pipelines/scrape/central_acts/run.py --stage es --recreate-index
```

**Data flow:**
India Code API → download PDFs locally → PyMuPDF extract (Tesseract OCR fallback)
→ semantic chunk + embed
→ ADLS `processed/central_acts/{Y}/{doc_id}.json`
→ ES `central_acts`

PDFs are not stored in ADLS. Processing uploads `app/central_acts/` (text) and
`processed/central_acts/` (chunks).

The scrape and process code is in `pipeline/`.

**Process stage**

- Acts already in `processed/central_acts/` are skipped. Storage is the record; no local progress
  file is read. `--no-resume` reprocesses and overwrites them.
- An act is **deferred** (nothing is stored, a later run tries again) when a listed PDF is not
  downloaded, the PDF cannot be opened or has no pages, it needs OCR that is unavailable or
  fails, or the new result has no chunks and a copy is already stored.
- A metadata-only document is stored only when no PDF is listed, or the text layer is too short.
  A short scanned act that OCR cannot read stays deferred.
- Needs a CUDA GPU, or `--no-gpu`.
- OCR needs `pytesseract`, `pdf2image`, and the tesseract and poppler binaries.
- Process after scraping has finished. PDFs left truncated by scrapes before December 2026 are
  not downloaded again; delete them first.

## State Acts

```bash
python pipelines/scrape/state_acts/run.py --all-states               # all 36 states
python pipelines/scrape/state_acts/run.py --states karnataka,delhi   # specific states
python pipelines/scrape/state_acts/run.py --stage scrape --all-states
python pipelines/scrape/state_acts/run.py --stage process --all-states --gpu-workers 8
python pipelines/scrape/state_acts/run.py --stage process --states goa --no-gpu
python pipelines/scrape/state_acts/run.py --stage es --all-states
```

**Data flow:**
India Code API (36 states/UTs) → download PDFs locally
→ Surya OCR (image PDFs) + IndicTrans2 translation (non-English)
→ semantic chunk + embed
→ ADLS `state_acts/processed/state={S}/year={Y}/{doc_id}.json`
→ ES `state_acts`

Processing uses a GPU queue scheduler: states are assigned round-robin across `--gpu-workers` GPUs (default 8). Each GPU processes one state at a time.

PDFs are not stored in ADLS. The scrape and process code is in `pipeline/`.

**Process stage**

- Acts already in `state_acts/processed/` are skipped. Storage is the record; no local progress
  file is read. `--no-resume` reprocesses and overwrites them.
- An act is **deferred** (nothing is stored, a later run tries again) when a listed PDF is not
  downloaded, the PDF cannot be opened or has no pages, it needs OCR or translation that is
  unavailable or fails, it is in a non-Latin script whose language is not identified, or the new
  result has no chunks and a copy is already stored.
- Needs a CUDA GPU, or `--no-gpu` (one state at a time).
- OCR needs `surya-ocr` and `pdf2image`; translation needs `IndicTransToolkit` and
  `langdetect`. Without them, acts that need them are deferred.
- `run.py` waits 15 minutes for new metadata before it finishes each state. It shows each state's
  counts; the reason for each deferred act is in `process_state_acts.log`.
- Process after scraping has finished. An act whose PDF is still downloading is deferred.

## Legal Dictionary

```bash
python pipelines/legal_dictionary/run.py
python pipelines/legal_dictionary/run.py --recreate-index   # refused while the index holds documents
python pipelines/legal_dictionary/run.py --no-resume
```

**Data flow:**
Azure AI Search `legal-dictionary-index-india` (~5,014 terms)
→ embed definition text → ES `legal_dictionary`

This is a one-time migration from AI Search, not an ongoing ingestion pipeline.
Resume is tracked locally in `pipeline_progress/done_ids_legal_dictionary.jsonl`.
