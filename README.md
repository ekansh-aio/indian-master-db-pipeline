# India Legal Data Pipeline

Collects Indian legal documents from the official portals, stores them in Azure Data Lake Storage
(ADLS), chunks and embeds them, and indexes them into a self-hosted Elasticsearch cluster.

## Pipelines

Judgments run in two stages: **scrape** (eCourts → ADLS `pdf/` + `app/`) and **process**
(`app/` → chunk → `processed/` → embed → ES).

| Collection | Ingest (source → ADLS) | Process (ADLS → ES) | ES index |
|---|---|---|---|
| HC | `pipelines/scrape/hc/run.py` (eCourts) | `pipelines/process/hc.py` | `hc_judgements` |
| SC | `pipelines/scrape/sc/run.py` (stored PDFs, local PDFs, or `scr.sci.gov.in` via `--source mine`; see [its README](pipelines/scrape/sc/README.md)) | `pipelines/process/sc.py` | `sc_judgements` |
| Central Acts | `pipelines/scrape/central_acts/run.py` (indiacode; scrape + process + ES in one; processing: GPU, or `--no-gpu`) | — | `central_acts` |
| State Acts | `pipelines/scrape/state_acts/run.py` (indiacode; scrape + process + ES in one; processing: GPU, or `--no-gpu`) | — | `state_acts` |
| Legal Dictionary | one-time migration: `pipelines/legal_dictionary/run.py` | — | `legal_dictionary` |

**Deprecated:** the S3 batch upload pipeline in `pipelines/legacy/` is kept for reference only. Its
scripts refuse to run.

## Quick Start

```bash
cp .env.example .env          # fill in ADLS and ES credentials
pip install -r requirements.txt

# HC: scrape, then process
python pipelines/scrape/hc/run.py --all-courts --start-date 2024-01-01 --end-date 2024-03-31
python pipelines/process/hc.py --year-range 2024 2024

# HC: pick up where the last run stopped
python pipelines/scrape/hc/run.py --all-courts

# SC: build app/ documents from PDFs already in storage, then process
python pipelines/scrape/sc/run.py --source adls-pdf --year-range 2025 2026
python pipelines/process/sc.py --year-range 2025 2026

# SC: from the website; batches of 20 downloads, 5-minute cooldown with chunking
python pipelines/scrape/sc/run.py --source mine --start-date 2025-10-01 --end-date 2025-10-31

# Acts: add --no-gpu without a GPU; see pipelines/README.md for what gets deferred
python pipelines/scrape/central_acts/run.py
python pipelines/scrape/state_acts/run.py --all-states
```

Give `--start-date` for a backfill. Without it, each court resumes from its saved cursor, so
dates before the cursor are not searched.

## HC scraper

### Options

| Flag | Meaning |
|---|---|
| `--court 33~10` / `--all-courts` | What to scrape (one is required, unless `--status`) |
| `--start-date`, `--end-date` | Decision date range. Start defaults to the saved cursor, end to today |
| `--workers N` | Courts scraped in parallel (default 4) |
| `--max-rps N` | Ceiling on portal requests per second across all workers (default 6, env `SCRAPE_MAX_RPS`) |
| `--status` | Show cursors, unfinished judgments and index sizes |
| `--dry-run` | Search only; no downloads or uploads (the local index is still filled from ADLS) |
| `--limit N` | Stop after N completed judgments (testing) |
| `--rescan` | Search finished months again |
| `--sync-index` | Rebuild the local index by listing ADLS instead of reading inventories |
| `--retry-dead` | Give parked judgments a new set of attempts |
| `--db-path` | Scrape tracker DB (default `pipelines/scrape/hc/scrape.db`) |

`SCRAPE_MAX_ATTEMPTS` (default 3) sets the attempts per judgment, and `SCRAPE_FLUSH_SECONDS`
(default 1800) how often ADLS inventories are written during a run.

### Load on the portal

All requests share one pacer. It slows down on network errors and on HTTP 408, 429 and 5xx,
honours `Retry-After`, adds random jitter and a short break every 50 requests, and speeds up
again (never past `--max-rps`) while requests succeed. Repeated failures pause all requests for
60 s, doubling to 10 min. A portal that stays down, or keeps answering 403, ends the whole run;
start it again later.

### Resume and duplicates

State lives in two SQLite files next to the scraper: `scrape.db` (PDF index, cursors, finished
months, failures) and `upload_tracker.db` (`app/` index). Keep both between runs.

- Before a year is touched, the files ADLS already holds for it (from this or an earlier
  pipeline) are indexed and are not downloaded again. A stored PDF without an `app/` doc is
  turned into one straight from ADLS. If ADLS cannot be read, the run stops.
- Each court is walked month by month, oldest first. A month is skipped on later runs once it was
  completed at least 14 days after it ended.
- A month is finished only if the portal returned as many results as it announced. Otherwise
  the court ends with an error and the month is searched again next run.
- Automatic runs start at 2008 until that stretch is finished, even if a later date range was
  scraped first. A future `--end-date` counts as today.
- `--sync-index` also forgets files that are gone from ADLS, so they are downloaded again
  (`--rescan` for finished months). If 20 or more, and over half of a year, are gone, the index
  is left alone and an error is logged.
- Only one run at a time may use a tracker DB.
- Ctrl-C stops after the current judgment (press twice to force). Run the same command to resume.

### Failures

A judgment that fails is recorded with its reason and does not stop the run.

| Reason | What happens |
|---|---|
| `download_fail`, `no_pdf_link`, `bad_format`, `truncated_pdf`, `upload_fail`, `app_upload_fail`, `storage_read_fail`, `error`, `not_returned` | Retried on later runs, then parked after `SCRAPE_MAX_ATTEMPTS` |
| `needs_ocr`, `encrypted_pdf`, `unreadable_pdf` | PDF is stored, no `app/` doc is built, parked at once |
| `parse_fail` | Search result could not be read; parked at once |

A retry happens when a later run's date range covers the judgment (any older date when
`--start-date` is omitted). Five failed uploads in a row stop that court.

The scraper exits with code 1 if a court failed or an inventory file could not be written.

### Local assets

The scraper looks for local assets first:

```text
pipelines/scrape/hc/assets/court-codes.json
pipelines/scrape/hc/assets/captcha.onnx
```

If those files are not present, it falls back to `SCRAPER_REPO` / `--scraper-repo`.
The ONNX model is intentionally gitignored.

## Processing (`process/hc.py`, `process/sc.py`)

Progress is tracked with inventory files in ADLS, so re-running skips completed work:

- `_inventory.json` — source files in `app/`, and chunked files in `processed/`
- `_inventory_es.json` — docs uploaded to ES

- Progress is saved about every 10 minutes and when a year ends, including a year that fails.
- A document that cannot be read or chunked is logged and skipped; the rest of its batch continues.
- When ES is unreachable, restarting or overloaded, the run waits and tries again for up to 30
  minutes per request (`ES_OUTAGE_SECONDS`, default 1800). This holds for all four collections.
- Three failed ES batches in a row end that year; the run moves on to the next year.
- An HC inventory that holds bare file names (from the old pipeline) is rebuilt from a folder
  listing, which takes a while for large years.
- Documents with no text are logged and looked at again on the next run.
- The exit code is 1 if a year failed or any document had an error. Run it again to retry.

Use `--no-resume` to force a full reprocess.

Stage B can fail at start when huggingface.co is unreachable, even with the embedding model
already downloaded. Once the models are cached, set `HF_HUB_OFFLINE=1`.

## Repository Layout

```
masdb_pipeline-ind/
├── pipelines/
│   ├── scrape/                 # Source = eCourts / indiacode portals
│   │   ├── hc/  run.py, downloader.py, session.py, pacer.py, tracker.py, storage_index.py, assets/
│   │   ├── sc/  run.py, ingest.py, source.py, local_sources.py, my_source.py
│   │   ├── central_acts/  run.py, scrape.py, process.py
│   │   └── state_acts/    run.py, scrape.py, process.py
│   ├── process/                # Stage B
│   │   ├── hc.py               # app/ → processed/ → ES (hc_judgements)
│   │   └── sc.py               # app/ → processed/ → ES (sc_judgements)
│   ├── legacy/                 # DEPRECATED S3 pipeline, reference only
│   └── legal_dictionary/       # One-time Azure AI Search → ES migration
├── pipeline/               # Acts scrape + process scripts, called from pipelines/scrape/*_acts/
├── core/                   # Shared infrastructure
├── schemas/                # Elasticsearch index mappings (one per collection)
├── utils/                  # Small shared utilities
├── tests/                  # Offline tests; tests/local/ holds fake ADLS, ES and portal
├── final_model/            # Fine-tuned RoBERTa role classifier weights
├── config.py               # All config loaded from .env
└── requirements.txt
```

## Tests

No portal, storage or cluster is contacted.

```bash
python -m unittest discover -s tests -p "test_*.py"
python -m unittest pipelines.scrape.hc.test_downloader
```

## Credentials

All credentials live in `.env` (never committed). Required variables:

```
ADLS_ACCOUNT_NAME / ADLS_ACCOUNT_KEY / ADLS_CONTAINER_NAME
ES_URL / ES_API_KEY
APISETU_CLIENT_ID / APISETU_API_KEY    # acts scrapers only, see pipelines/README.md
```

See `.env` for the full list including GPU parallelism tuning.
