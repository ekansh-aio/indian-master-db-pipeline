"""
Sources that need no website.

  FolderSource    PDFs in a local folder, with optional metadata beside them
  AdlsPdfSource   PDFs already in ADLS pdf/ that have no app/ document yet
"""

import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Iterator

from azure.core.exceptions import ResourceNotFoundError

from pipelines.scrape.sc.source import JudgmentSource, Record, SourceError

log = logging.getLogger("sc.ingest.source")

_METADATA = ("title", "decision_date", "judge", "cnr", "disposal_nature",
             "pdf_link", "language", "extra")


class FolderSource(JudgmentSource):
    """Every *.pdf under a folder.

    Metadata is optional, in a file of the same name ending .json:
      {"year": 2026, "title": "...", "decision_date": "2026-01-15", "judge": "..."}
    Without a "year" it is taken from decision_date, else from a file name that
    starts with it (2026_...).
    """
    name = "folder"
    min_interval = 0.0
    track_windows = False
    max_failures_in_a_row = None

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise ValueError(f"not a folder: {self.folder}")

    def search(self, from_date: date, to_date: date) -> Iterator[Record]:
        pdfs = sorted(p for p in self.folder.rglob("*")
                      if p.is_file() and p.suffix.lower() == ".pdf")
        log.info("  %d PDFs in %s", len(pdfs), self.folder)
        for pdf in pdfs:
            record = self._record(pdf)
            # year 0 = unknown: passed on so the ingest reports it
            if record.year == 0 or from_date.year <= record.year <= to_date.year:
                yield record

    @staticmethod
    def _record(pdf: Path) -> Record:
        meta = {}
        sidecar = pdf.with_suffix(".json")
        if sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
                if not isinstance(meta, dict):
                    raise ValueError("not a JSON object")
            except (OSError, ValueError) as e:
                log.warning("  ignoring unreadable metadata %s: %s", sidecar.name, e)
                meta = {}
        key = str(meta.get("key") or
                  re.sub(r"[^A-Za-z0-9_.-]+", "_", pdf.stem).strip("_.-"))
        named = re.match(r"(?:19|20)\d\d(?=_)", key)
        year = 0
        for value in (meta.get("year"), str(meta.get("decision_date") or "")[:4],
                      named.group(0) if named else ""):
            if re.fullmatch(r"[0-9]{4}", str(value or "")):
                year = int(value)
                break
        fields = {k: meta[k] for k in _METADATA if meta.get(k)}
        return Record(key=key, year=year, ref=pdf, **fields)

    def fetch(self, record: Record) -> bytes:
        try:
            return record.ref.read_bytes()
        except OSError as e:
            raise SourceError(f"cannot read {record.ref}: {e}")


class AdlsPdfSource(JudgmentSource):
    """The English PDFs already stored under pdf/Supreme_Court_Judgements/."""
    name = "adls-pdf"
    min_interval = 0.0
    track_windows = False
    max_failures_in_a_row = None

    def __init__(self, fs, pdf_root: str):
        self.fs = fs
        self.pdf_root = pdf_root

    def search(self, from_date: date, to_date: date) -> Iterator[Record]:
        for year in range(from_date.year, to_date.year + 1):
            folder = f"{self.pdf_root}/year={year}/english"
            try:
                names = [p.name for p in self.fs.get_paths(path=folder, recursive=False)
                         if not p.is_directory and p.name.endswith(".pdf")]
            except ResourceNotFoundError:
                continue
            log.info("  year %d: %d stored PDFs", year, len(names))
            for name in sorted(names):
                stem = name.rsplit("/", 1)[-1][:-len(".pdf")]
                yield Record(key=stem, year=year, ref=name)

    def fetch(self, record: Record) -> bytes:
        return self.fs.get_file_client(record.ref).download_file().readall()
