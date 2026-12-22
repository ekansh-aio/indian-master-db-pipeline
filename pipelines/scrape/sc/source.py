"""
What the SC ingest needs from a source of judgments.

A source answers two questions: which judgments exist between two dates, and
what are the bytes of one of them. Everything else (PDF checks, duplicates,
retries, resume, uploads, inventories) is done by ingest.py, so a source stays
small. Built-in sources are in local_sources.py. Your own goes in my_source.py.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable, Optional


@dataclass
class Record:
    """One judgment, as a source describes it. Only key and year are required."""
    key: str                    # file name without extension, the same on every run
    year: int                   # year folder it is stored under
    title: str = ""
    decision_date: str = ""     # "YYYY-MM-DD"
    judge: str = ""
    cnr: str = ""
    disposal_nature: str = ""
    pdf_link: str = ""
    language: str = "english"   # "regional" stores the PDF only
    extra: dict = field(default_factory=dict)   # any other metadata for app/
    ref: Any = None             # whatever fetch() needs (a URL, a row id, ...)


class SourceError(Exception):
    """One search or one record failed. permanent=True: retrying cannot help."""

    def __init__(self, message: str, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


class StopRun(RuntimeError):
    """Stop the whole run now (refused, blocked, access expired, ...)."""


class JudgmentSource:
    name = "source"
    min_interval = 1.0          # seconds the ingest leaves between its calls
    track_windows = True        # remember finished date windows and skip them
    max_failures_in_a_row: Optional[int] = 5    # then stop the run; None = never

    def search(self, from_date: date, to_date: date) -> Iterable[Record]:
        """Every judgment between the two dates, both included."""
        raise NotImplementedError

    def fetch(self, record: Record) -> bytes:
        """The PDF of one judgment."""
        raise NotImplementedError

    def close(self) -> None:
        pass
