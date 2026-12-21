# scrape/sc — Supreme Court ingest

Stores judgments in ADLS as `pdf/` + `app/`, ready for `pipelines/process/sc.py`.

## Sources

| `--source` | Reads from | Use it for |
|---|---|---|
| `adls-pdf` | PDFs already in `pdf/Supreme_Court_Judgements/year=Y/english/` | building missing `app/` documents |
| `folder` | `*.pdf` under `--folder` | judgments you downloaded yourself |
| `mine` | `scr.sci.gov.in` via `my_source.py` | judgments from the Supreme Court website |

```bash
# See what would be built. Writes nothing to ADLS.
python pipelines/scrape/sc/run.py --source adls-pdf --year-range 2025 2026 --dry-run

# Build it, then process it
python pipelines/scrape/sc/run.py --source adls-pdf --year-range 2025 2026
python pipelines/process/sc.py --year-range 2025 2026

python pipelines/scrape/sc/run.py --source folder --folder D:/judgments
```

`--source mine` is filled in: it searches `scr.sci.gov.in` for a date range and downloads
judgments, including regional-language PDFs. Its logic is adapted from
[vanga/indian-supreme-court-judgments](https://github.com/vanga/indian-supreme-court-judgments)
(CC-BY-4.0). It needs that project's CAPTCHA model, which is gitignored (~95 MB):

```bash
curl -L -o pipelines/scrape/sc/assets/captcha.onnx \
  https://raw.githubusercontent.com/vanga/indian-supreme-court-judgments/main/src/captcha_solver/captcha.onnx
```

Be gentle with the portal: `--max-rps` and the shared pacer apply to all its requests, adding
random jitter and a short break every 50 requests.

The portal stops serving PDFs after about 20 downloads. `--source mine` fetches in batches of 20,
then pauses all requests for at least 5 minutes while it processes that batch and runs Stage B
chunking for just those documents; the next batch starts when both are done.

```bash
python pipelines/scrape/sc/run.py --source mine --start-date 2025-10-01 --end-date 2025-10-31
```

For `folder`, each PDF may have a metadata file of the same name ending `.json`:

```json
{"year": 2026, "title": "A v. B", "decision_date": "2026-01-15", "judge": "...", "cnr": "..."}
```

Without a `year`, it is taken from `decision_date`, else from a file name starting `2026_`.

## Options

| Option | Meaning |
|---|---|
| `--year`, `--year-range`, `--start-date`, `--end-date` | what to walk |
| `--dry-run` | list what would be stored |
| `--limit N` | stop after N judgments |
| `--english-only` | skip regional-language PDFs (to get them later, add `--rescan`: their months count as finished) |
| `--rescan` | search finished months again |
| `--status` | progress and failures |
| `--retry-dead` | queue parked failures again |
| `--max-attempts N` | tries before a failure is parked (default 3) |
| `--max-rps N` | request ceiling for calls sent through `PACER` |
| `--db PATH` | tracker database (default `sc_ingest.db` in this folder) |

Exit code: 0 clean; 1 something failed or the run stopped; 2 bad arguments.

## Resume and duplicates

- Run the same command again after any stop. Ctrl-C stops after the current judgment.
- Law report names are stored the way ADLS has them: `2024_2_217_241` from the portal is
  `2024_2_217_241_EN`, under the year in the name unless it is already under another.
- An existing `app/` document is never overwritten. A stored PDF is reused, not fetched again.
- With `mine`, a finished month is skipped once it has been searched at least 30 days after it
  ended; newer ones are searched again. A month that returned nothing is always searched again.
  Without dates, the run starts 30 days before the end of what is finished, plus the older
  months that hold a judgment awaiting a retry.
- The first run decides how far back the archive goes: later runs without dates never look
  before it. Give `--start-date` or `--year-range` for anything earlier.
- A PDF identical to one already ingested under another name is parked as `duplicate_pdf`,
  unless the two have different CNRs: connected cases are each stored.
- Each run lists the folders of the years it touches, so a file deleted from ADLS is stored
  again when its month is searched (`--rescan` for a finished month).
- New `app/` documents use the file name as `doc_id`. Older ones keep their hash ids.
- One run at a time per tracker database.

## Failures

| Reason | What happens |
|---|---|
| fetch errors, `bad_format`, `truncated_pdf`, upload failures | retried next run, then parked |
| `needs_ocr`, `encrypted_pdf`, `unreadable_pdf` | PDF kept, no `app/` document, parked |
| `not_returned` (a failed judgment its month no longer lists) | retried next run, then parked |
| `duplicate_pdf`, `SourceError(permanent=True)` | parked |

With `mine`, an empty PDF means the portal is withholding documents for a few minutes. The source
pauses all requests for 3 minutes, solves a fresh CAPTCHA and retries (up to three times); if the
PDF is still empty, the run stops instead of spending a retry attempt on every judgment.

`--retry-dead` queues parked judgments again, and their finished months are searched again.

The run stops when storage cannot be listed, 5 uploads fail in a row, or, with `mine`, 5
downloads or 3 searches fail in a row.

## Files

```
run.py            entry point
ingest.py         checks, duplicates, retries, uploads
source.py         Record and the source interface
local_sources.py  adls-pdf and folder
my_source.py      SCR website source
```
