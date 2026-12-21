#!/usr/bin/env python3
"""
Verify what the HC eCourts scraper wrote, after a live or replayed run.

Point it at the local ADLS root the scraper wrote to (LOCAL_ADLS_ROOT) and the
scraper's tracker DB. It checks, per year:

  pdf/  every .pdf is a real PDF (magic bytes, not an HTML error page) and the
        pdf/ _inventory.json lists exactly the PDFs on disk
  app/  every doc JSON has a CNR that matches its court, a decision date inside
        the scraped window, non-empty judgment text, and a PDF in pdf/
        the app/ _inventory.json lists exactly the docs on disk, using paths
        relative to the year root (what pipelines/process/hc.py reads)
  db    the resume cursor, finished windows and recorded failures

Exit code 0 = every check passed, 1 = at least one failed.

Usage:
  python tests/local/verify_scrape.py --root <LOCAL_ADLS_ROOT> --db <tracker.db>
         --start-date 2024-03-01 --end-date 2024-03-31
"""

import argparse
import json
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

CONTAINER = "raw"
PDF_PREFIX = "pdf/High_Court_Judgements"
APP_PREFIX = "app/High_Court_Judgements"
CNR_RE = re.compile(r"^[A-Z]{4}\d{12}$")

failures: list[str] = []


def check(ok: bool, msg: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)
    return ok


def parse_date(s: str):
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except (ValueError, AttributeError):
            pass
    return None


def load_inventory(path: Path) -> set | None:
    if not path.exists():
        return None
    return set(json.loads(path.read_text(encoding="utf-8")).get("files", []))


def verify_year(base: Path, year_dir: Path, start, end) -> None:
    year = year_dir.name.split("=", 1)[1]
    print(f"\n== year={year} ==")
    pdf_year = base / PDF_PREFIX / year_dir.name
    app_year = base / APP_PREFIX / year_dir.name

    # ── pdf/ ───────────────────────────────────────────────────────────────
    pdfs = sorted(pdf_year.rglob("*.pdf"))
    check(bool(pdfs), f"pdf/: {len(pdfs)} PDFs present")
    bad = [p.name for p in pdfs if p.read_bytes()[:5] != b"%PDF-"]
    check(not bad, f"pdf/: all PDFs have %PDF- magic bytes"
                   + (f" (bad: {bad[:5]})" if bad else ""))
    small = [p.name for p in pdfs if p.stat().st_size < 1024]
    check(not small, "pdf/: no PDF under 1 KB (error pages, truncated downloads)"
                     + (f" (small: {small[:5]})" if small else ""))

    pdf_inv = load_inventory(pdf_year / "_inventory.json")
    if check(pdf_inv is not None, "pdf/: _inventory.json exists"):
        on_disk = {p.relative_to(pdf_year).as_posix() for p in pdfs}
        names = {p.name for p in pdfs}
        # Accept either relative paths or bare names, whichever the writer used.
        inv_norm = {i.split("year=", 1)[-1].split("/", 1)[-1] if "year=" in i else i
                    for i in pdf_inv}
        listed = {i for i in inv_norm if i.endswith(".pdf")}
        match = listed in (on_disk, names) or {Path(i).name for i in listed} == names
        check(match, f"pdf/: inventory lists the {len(pdfs)} PDFs on disk "
                     f"(inventory has {len(listed)} .pdf entries)")

    # ── app/ ───────────────────────────────────────────────────────────────
    docs = sorted(p for p in app_year.rglob("*.json") if not p.name.startswith("_"))
    check(bool(docs), f"app/: {len(docs)} doc JSONs present")
    pdf_stems = {p.stem for p in pdfs}
    problems: dict[str, list[str]] = {}
    for p in docs:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            problems.setdefault("unreadable JSON", []).append(f"{p.name}: {e}")
            continue
        court_dir = next((x.split("=", 1)[1] for x in p.parts if x.startswith("court=")), "")
        cnr = str(d.get("cnr", ""))
        if not CNR_RE.match(cnr):
            problems.setdefault("CNR not 4 letters + 12 digits", []).append(f"{p.name}: {cnr!r}")
        if d.get("doc_id") != p.stem:
            problems.setdefault("doc_id != filename", []).append(p.name)
        if not p.stem.startswith(cnr or "\0"):
            problems.setdefault("filename does not start with CNR", []).append(p.name)
        if str(d.get("court", "")) != court_dir:
            problems.setdefault("court field != court= dir", []).append(
                f"{p.name}: {d.get('court')!r} vs {court_dir!r}")
        if len(str(d.get("judgment_text", "")).strip()) < 50:
            problems.setdefault("judgment_text empty or under 50 chars", []).append(p.name)
        dd = parse_date(str(d.get("decision_date", "")))
        if dd is None:
            problems.setdefault("decision_date unparseable", []).append(
                f"{p.name}: {d.get('decision_date')!r}")
        elif start and end and not (start <= dd <= end):
            problems.setdefault("decision_date outside scraped window", []).append(
                f"{p.name}: {dd}")
        if p.stem not in pdf_stems:
            problems.setdefault("no matching PDF in pdf/", []).append(p.name)
    check(not problems, f"app/: all {len(docs)} docs pass field checks")
    for k, v in problems.items():
        print(f"         {k}: {len(v)}  e.g. {v[:3]}")

    app_inv = load_inventory(app_year / "_inventory.json")
    if check(app_inv is not None, "app/: _inventory.json exists"):
        on_disk = {p.relative_to(app_year).as_posix() for p in docs}
        check(app_inv == on_disk,
              f"app/: inventory == docs on disk, relative to year root "
              f"(inventory {len(app_inv)}, disk {len(on_disk)}, "
              f"missing {len(on_disk - app_inv)}, extra {len(app_inv - on_disk)})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="LOCAL_ADLS_ROOT the scraper wrote to")
    ap.add_argument("--db", required=True, type=Path, help="scraper tracker DB (--db-path)")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    a = ap.parse_args()

    start = parse_date(a.start_date) if a.start_date else None
    end = parse_date(a.end_date) if a.end_date else None
    base = a.root / CONTAINER
    years = sorted((base / APP_PREFIX).glob("year=*")) + sorted(
        y for y in (base / PDF_PREFIX).glob("year=*")
        if not (base / APP_PREFIX / y.name).exists())
    if not check(bool(years), f"output under {base}"):
        return 1
    for y in years:
        verify_year(base, y, start, end)

    print("\n== tracker ==")
    if check(a.db.exists(), f"tracker DB {a.db}"):
        c = sqlite3.connect(str(a.db))
        prog = c.execute("SELECT court, bench, scraped_through FROM scrape_progress").fetchall()
        windows = c.execute("SELECT court, from_date, to_date FROM windows_done"
                            " ORDER BY court, from_date").fetchall()
        failed = c.execute("SELECT status, reason, COUNT(*) FROM failures"
                           " GROUP BY status, reason").fetchall()
        print(f"  cursor: {prog}")
        print(f"  finished windows: {len(windows)}  e.g. {windows[-3:]}")
        print(f"  failures (status, reason, count): {failed or 'none'}")
        if end:
            # A cursor short of --end-date means a window was not walked to the end.
            behind = [p for p in prog if parse_date(p[2]) and parse_date(p[2]) < end]
            check(bool(prog) and not behind,
                  "cursor reached --end-date" + (f" (behind: {behind})" if behind else ""))

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
