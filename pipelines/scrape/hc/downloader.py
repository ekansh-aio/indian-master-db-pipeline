"""
eCourts judgment downloader — ported from indian-high-court-judgments/download.py.

For every search result:
  1. identify it (court + file stem) and skip it if the index already has both
     its PDF and its app/ doc, whichever pipeline stored them;
  2. take the PDF from ADLS if it is already there, otherwise download it;
  3. check that it really is a readable PDF;
  4. upload the PDF to pdf/ and the text + metadata doc to app/.

A judgment that does not complete is written to the failures table with the
reason, so it is retried later (or parked) instead of being lost. A problem that
is not about one judgment (storage down, search broken) raises, so the date
window is not marked as done.
"""

import hashlib
import json
import logging
import re
import threading
import urllib.parse
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup
from lxml import html as LH

from core.pdf_check import inspect_pdf, looks_garbled
from pipelines.scrape.hc.pacer import PACER, PortalAbort
from pipelines.scrape.hc.session import (
    ECourtSession, ROOT_URL, SEARCH_URL, PDF_LINK_URL,
)
from pipelines.scrape.hc.tracker import (
    clear_failure, dead_reasons, failure_statuses, file_insert, file_size, find_doc,
    record_failure,
)

log = logging.getLogger("hc.scrape.downloader")

PAGE_SIZE          = 1000
NO_CAPTCHA_BATCH   = 25
PDF_DL_RETRIES     = 3
UPLOAD_RETRIES     = 3
SEARCH_RETRIES     = 5
PROGRESS_INTERVAL  = 500   # log a progress line every N results processed
MAX_UPLOAD_STREAK  = 5     # consecutive failed uploads before giving up on storage
MIN_PDF_BYTES      = 1024  # a stored "PDF" smaller than this is a portal error page
TRANSIENT_STATUSES = (408, 429, 500, 502, 503, 504)

# failure reason -> stats bucket
_STAT_FOR_REASON = {
    "parse_fail": "parse_fail",
    "download_fail": "download_fail",
    "no_pdf_link": "download_fail",
    "bad_format": "download_fail",
    "truncated_pdf": "download_fail",
    "storage_read_fail": "storage_fail",
    "upload_fail": "upload_fail",
    "app_upload_fail": "app_upload_fail",
    "needs_ocr": "no_text",
    "unreadable_pdf": "no_text",
    "encrypted_pdf": "no_text",
    "garbled_text": "no_text",
}

# ── search payload template ────────────────────────────────────────────────────
_SEARCH_PAYLOAD_TEMPLATE = (
    "sEcho=1&iColumns=2&sColumns=,&iDisplayStart=0&iDisplayLength=100"
    "&mDataProp_0=0&sSearch_0=&bRegex_0=false&bSearchable_0=true&bSortable_0=true"
    "&mDataProp_1=1&sSearch_1=&bRegex_1=false&bSearchable_1=true&bSortable_1=true"
    "&sSearch=&bRegex=false&iSortCol_0=0&sSortDir_0=asc&iSortingCols=1"
    "&search_txt1=&search_txt2=&search_txt3=&search_txt4=&search_txt5="
    "&pet_res=&state_code=27~1&state_code_li=&dist_code=null&case_no=&case_year="
    "&from_date=&to_date=&judge_name=&reg_year=&fulltext_case_type="
    "&int_fin_party_val=undefined&int_fin_case_val=undefined"
    "&int_fin_court_val=undefined&int_fin_decision_val=undefined"
    "&act=&sel_search_by=undefined&sections=undefined&judge_txt=&act_txt="
    "&section_txt=&judge_val=&act_val=&year_val=&judge_arr=&flag="
    "&disp_nature=&search_opt=PHRASE&date_val=ALL&fcourt_type=2"
    "&citation_yr=&citation_vol=&citation_supl=&citation_page="
    "&case_no1=&case_year1=&pet_res1=&fulltext_case_type1="
    "&citation_keyword=&sel_lang=&proximity=&neu_cit_year=&neu_no="
    "&ajax_req=true&app_token=1fbc7fbb840eb95975c684565909fe6b3b82b8119472020ff10f40c0b1c901fe"
)

_PDF_LINK_PAYLOAD_TEMPLATE = (
    "val=0&lang_flg=undefined&path=cnrorders/taphc/orders/2017/dummy.pdf"
    "&search=+&citation_year=&fcourt_type=2&file_type=undefined"
    "&nc_display=undefined&ajax_req=true"
    "&app_token=c64944b84c687f501f9692e239e2a0ab007eabab497697f359a2f62e4fcd3d10"
)


class DocFailure(Exception):
    """One judgment could not be completed. permanent = retrying cannot help."""

    def __init__(self, reason: str, detail: str = "", permanent: bool = False):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason    = reason
        self.detail    = detail
        self.permanent = permanent


class StorageUnavailable(RuntimeError):
    """ADLS cannot be relied on, so carrying on would only waste downloads."""


class SearchError(RuntimeError):
    """The search for a date window could not be completed."""


@dataclass
class Judgment:
    """One search result, as far as it could be identified."""
    key: str                      # "<court>/<stem>", or "<court>/row:<hash>"
    html: str
    fragment: str = ""
    bench: str = ""
    year: int = 0
    decision_date: Optional[str] = None   # YYYY-MM-DD
    error: str = ""               # why the result card could not be parsed


def _parse_search_payload() -> dict:
    qs = urllib.parse.parse_qs(_SEARCH_PAYLOAD_TEMPLATE)
    return {k: v[0] for k, v in qs.items()}


def _parse_pdf_link_payload() -> dict:
    qs = urllib.parse.parse_qs(_PDF_LINK_PAYLOAD_TEMPLATE)
    return {k: v[0] for k, v in qs.items()}


_OPEN_PDF = re.compile(
    r"""open_pdf\(\s*(['"]).*?\1\s*,\s*(['"]).*?\2\s*,\s*(['"])(.*?)\3""")


def _extract_pdf_fragment(onclick: str) -> Optional[str]:
    """PDF path from open_pdf('a','b','path'), single or double quotes."""
    m = _OPEN_PDF.search(onclick)
    if m:
        return m.group(4).split("#")[0]
    return None


def _inspect_pdf(data: bytes) -> tuple[str, str]:
    """inspect_pdf, also rejecting text that is only symbols (broken fonts)."""
    problem, text = inspect_pdf(data)
    if not problem and looks_garbled(text):
        return "garbled_text", ""
    return problem, text


def _extract_bench(pdf_fragment: str) -> Optional[str]:
    """Extract bench name from fragment like cnrorders/sikkimhc_pg/orders/..."""
    parts = Path(pdf_fragment).parts
    if "cnrorders" in parts:
        idx = parts.index("cnrorders")
        # the part after the bench folder must exist, or "bench" is the file itself
        if idx + 2 < len(parts):
            return parts[idx + 1]
    return None


def _extract_case_details(raw_html: str) -> dict:
    """Parse all structured fields from the portal HTML card."""
    result = {
        "cnr": "", "date_of_registration": "", "decision_date": None,
        "disposal_nature": "", "court": "", "title": "", "judge": "",
    }
    if not raw_html:
        return result
    try:
        tree = LH.fromstring(raw_html)
        def _first(xpath):
            vals = tree.xpath(xpath)
            return vals[0].strip() if vals else ""

        result["cnr"]  = _first(
            './/span[contains(text(),"CNR")]/following-sibling::font/text()')
        result["date_of_registration"] = _first(
            './/span[contains(text(),"Date of registration")]/following-sibling::font/text()')
        result["decision_date"] = _first(
            './/span[contains(text(),"Decision Date")]/following-sibling::font/text()') or None
        result["disposal_nature"] = _first(
            './/span[contains(text(),"Disposal Nature")]/following-sibling::font/text()')
        court_raw = _first('.//span[contains(text(),"Court")]/text()')
        result["court"] = court_raw.split(":", 1)[1].strip() if ":" in court_raw else court_raw
        result["title"] = _first('.//button//text()')
        judge_raw = _first('.//strong/text()')
        result["judge"] = judge_raw.split(":", 1)[1].strip() if ":" in judge_raw else judge_raw
    except Exception as e:
        log.warning("  could not parse result card metadata: %s", e)
    return result


def _parse_decision_date(raw_html: str, stem: str) -> Optional[date]:
    """Decision date from the result card, else from the "_YYYY-MM-DD" file stem."""
    text = _extract_case_details(raw_html)["decision_date"]
    stem_date = re.search(r"_(\d{4}-\d{2}-\d{2})$", stem)
    for value, fmt in ((text, "%d-%m-%Y"),
                       (stem_date.group(1) if stem_date else None, "%Y-%m-%d")):
        if not value:
            continue
        try:
            parsed = datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
        if 1900 <= parsed.year <= date.today().year + 1:
            return parsed
    return None


def _build_app_doc(pdf_stem: str, year: int, court_s3: str, bench: str,
                   court_code: str, court_name: str,
                   raw_html: str, text: str,
                   decision_date: Optional[str] = None) -> dict:
    """
    Build the structured JSON document Stage B (chunk + embed) consumes,
    from the portal HTML metadata and the PDF text.
    """
    details = _extract_case_details(raw_html)
    if not details["cnr"]:
        m = re.match(r"([A-Z]{4}\d{12})_", pdf_stem)
        details["cnr"] = m.group(1) if m else ""
    if not details["decision_date"] and decision_date:
        details["decision_date"] = datetime.strptime(
            decision_date, "%Y-%m-%d").strftime("%d-%m-%Y")
    return {
        "doc_id":        pdf_stem,
        "doc_name":      f"{pdf_stem}.pdf",
        "year":          str(year),
        "court":         court_s3,
        "bench":         bench,
        "judgment_text": text,
        "court_name":    court_name,
        "title":         details["title"],
        "judge":         details["judge"],
        "cnr":           details["cnr"],
        "date_of_registration": details["date_of_registration"],
        "decision_date": details["decision_date"],
        "disposal_nature": details["disposal_nature"],
        "metadata": {
            "court_code":           court_code,
            "court_name":           court_name,
            "cnr":                  details["cnr"],
            "judge":                details["judge"],
            "date_of_registration": details["date_of_registration"],
            "decision_date":        details["decision_date"],
            "disposal_nature":      details["disposal_nature"],
            "court":                details["court"],
            "title":                details["title"],
        },
    }


def _announced_total(report: dict) -> Optional[int]:
    """How many results the portal says the search has, None if it does not say."""
    for name in ("iTotalDisplayRecords", "iTotalRecords"):
        try:
            return int(str(report[name]).replace(",", ""))
        except (KeyError, TypeError, ValueError):
            continue
    return None


class CourtScraper:
    """
    Scrapes eCourts for one court (and optionally one bench filter). One instance
    serves every date window of a run: call walk() per window.

    Args:
        court_code:    eCourts tilde format, e.g. "33~10"
        court_name:    Human-readable name for logging
        conn:          tracker connection indexing pdf/, failures and windows
        app_conn:      tracker connection indexing app/
        uploader:      Callable(adls_path, data_bytes) → error_str | ""
        adls_prefix:   ADLS root of the PDFs, e.g. "pdf/High_Court_Judgements"
        app_prefix:    ADLS root of the docs, e.g. "app/High_Court_Judgements"
        captcha_model_path: Path to local CAPTCHA ONNX model
        dist_code:     Optional bench filter (Madras uses "1"/"2")
        index:         StorageIndex that imports a year's existing ADLS files
        fs:            ADLS file system client for this thread (used by index)
        reader:        Callable(adls_path) → bytes | None, to reuse stored PDFs
        seen:          keys already handled in this run (share between benches)
        stop_event:    threading.Event — set to request early exit
    """

    def __init__(
        self,
        court_code: str,
        court_name: str,
        conn,
        app_conn,
        uploader,
        adls_prefix: str,
        app_prefix: str,
        captcha_model_path: Path,
        dataset: str = "HC_Scraped",
        app_dataset: str = "High_Court_Judgements",
        dist_code: Optional[str] = None,
        index=None,
        fs=None,
        reader=None,
        seen: Optional[set] = None,
        dry_run: bool = False,
        stop_event: Optional[threading.Event] = None,
        limit: Optional[int] = None,
        max_attempts: int = 3,
    ):
        self.court_code   = court_code
        self.court_s3     = court_code.replace("~", "_")
        self.court_name   = court_name
        self.dist_code    = dist_code
        self.conn         = conn
        self.app_conn     = app_conn
        self.uploader     = uploader
        self.adls_prefix  = adls_prefix
        self.app_prefix   = app_prefix
        self.dataset      = dataset
        self.app_dataset  = app_dataset
        self.captcha_model_path = captcha_model_path
        self.index        = index
        self.fs           = fs
        self.reader       = reader
        self.seen         = set() if seen is None else seen
        self.dry_run      = dry_run
        self.limit        = limit
        self.max_attempts = max_attempts
        self._stop        = stop_event or threading.Event()

        self.session = ECourtSession(court_code, captcha_model_path, self._stop)
        self._ready  = False          # session has cookies and a token
        self._since_refresh = 0       # portal downloads since session.init()
        self._completed     = 0       # judgments finished, for --limit
        self._upload_streak = 0
        self._statuses: dict[str, str] = {}
        self._dead: dict[str, str] = {}

        self.stats = {
            "pages": 0, "results": 0,
            "downloaded": 0, "backfilled": 0, "skipped": 0, "parked": 0,
            "uploaded": 0, "upload_fail": 0,
            "app_uploaded": 0, "app_upload_fail": 0,
            "download_fail": 0, "parse_fail": 0, "no_text": 0,
            "storage_fail": 0, "errors": 0,
            "session_refreshes": 0,
        }
        self.missing = 0              # results of the last walk the portal withheld
        self.walked = 0               # results met in the last walk
        self.lost = 0                 # of those, how many failed (scans excepted)
        self.empty_unconfirmed = False  # last walk found nothing, and no total
        self._announced = 0           # results it says the window has (0: unknown)
        self._month = ""              # "YYYY-MM" of the window being walked

    # ── identify ───────────────────────────────────────────────────────────────

    def _identify(self, row, to_date: str) -> Judgment:
        """Work out which judgment a search result is. Never raises."""
        html_str = ""
        try:
            html_str = row[1]
            soup = BeautifulSoup(html_str, "html.parser")
            if not (soup.button and "onclick" in soup.button.attrs):
                raise ValueError("no open_pdf button")
            fragment = _extract_pdf_fragment(str(soup.button["onclick"]))
            if not fragment:
                raise ValueError("no PDF path in onclick")
            bench = _extract_bench(fragment)
            if not bench:
                raise ValueError(f"no bench in PDF path {fragment}")
            if not fragment.lower().endswith(".pdf"):
                raise ValueError(f"PDF path does not name a .pdf: {fragment}")
            stem = Path(fragment).stem
            decided = _parse_decision_date(html_str, stem)
            year = decided.year if decided else int(to_date[:4])
            return Judgment(
                key=f"{self.court_s3}/{stem}", html=html_str, fragment=fragment,
                bench=bench, year=year,
                decision_date=decided.isoformat() if decided else None,
            )
        except Exception as e:
            raw = html_str if isinstance(html_str, str) and html_str else repr(row)
            digest = hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()[:16]
            return Judgment(key=f"{self.court_s3}/row:{digest}", html=raw,
                            error=str(e) or type(e).__name__)

    # ── ADLS ───────────────────────────────────────────────────────────────────

    def _sync_year(self, year: int) -> None:
        if self.index is None:
            return
        try:
            self.index.ensure_synced(self.fs, year)
        except Exception as e:
            raise StorageUnavailable(
                f"cannot read the files already stored for {year}: {e}") from e

    def _upload(self, root: str, rel_path: str, data: bytes, conn,
                dataset: str, reason: str) -> None:
        """Upload bytes to root/rel_path and index them. Raises DocFailure."""
        err = ""
        for attempt in range(UPLOAD_RETRIES):
            err = self.uploader(f"{root}/{rel_path}", data)
            if not err:
                file_insert(conn, rel_path, dataset, len(data),
                            datetime.now(timezone.utc).isoformat())
                self._upload_streak = 0
                return
            if attempt < UPLOAD_RETRIES - 1:
                log.debug("  upload retry %d for %s: %s", attempt + 1, rel_path, err)
                if self._stop.wait(2 ** attempt):
                    break
        self._upload_streak += 1
        raise DocFailure(reason, f"{rel_path}: {err}")

    def _stored_pdf(self, rel_path: str) -> Optional[bytes]:
        """A usable copy of the PDF from ADLS, or None to download it again."""
        assert self.reader is not None
        try:
            data = self.reader(f"{self.adls_prefix}/{rel_path}")
        except Exception as e:
            # Unknown whether it is there: do not ask the portal for it again.
            raise DocFailure("storage_read_fail", f"{rel_path}: {e}")
        if data is None or _inspect_pdf(data)[0] in ("bad_format", "truncated_pdf"):
            log.warning("  stored PDF is missing or broken, downloading again: %s",
                        rel_path)
            return None
        return data

    def _is_error_page(self, rel_path: str) -> bool:
        """True if the stored PDF is the portal's error page. Only files indexed
        as smaller than MIN_PDF_BYTES are opened: a few real PDFs are that small."""
        if not 0 < file_size(self.conn, rel_path) < MIN_PDF_BYTES:
            return False
        if self.reader is None:
            return True
        try:
            data = self.reader(f"{self.adls_prefix}/{rel_path}")
        except Exception as e:
            raise DocFailure("storage_read_fail", f"{rel_path}: {e}")
        return data is None or b"%PDF-" not in data[:1024]

    # ── PDF download ───────────────────────────────────────────────────────────

    def _download_pdf(self, pdf_fragment: str, row_pos: int) -> bytes:
        """
        Fetch a PDF from eCourts. Raises DocFailure.

        Network errors and overload statuses are retried PDF_DL_RETRIES times; a
        wrong answer (no link, error stub, non-PDF) is left for the next run.
        """
        payload = _parse_pdf_link_payload()
        payload["path"] = pdf_fragment
        payload["val"]  = str(row_pos)

        last_err = ""
        for attempt in range(PDF_DL_RETRIES):
            if attempt and self._stop.wait(2 ** (attempt - 1)):
                break
            payload["app_token"] = self.session.app_token
            try:
                resp = self.session.request_api("POST", PDF_LINK_URL, dict(payload))
                if resp.status_code in TRANSIENT_STATUSES:
                    last_err = f"HTTP {resp.status_code} on the PDF link"
                    continue
                try:
                    rd = resp.json()
                except ValueError:
                    raise DocFailure("no_pdf_link",
                                     f"non-JSON answer (HTTP {resp.status_code})")
                if not isinstance(rd, dict) or not rd.get("outputfile"):
                    raise DocFailure("no_pdf_link", str(rd)[:200])
                pdf_resp = PACER.send(
                    requests.get,
                    ROOT_URL + rd["outputfile"], verify=False,
                    headers=self.session.get_headers(), timeout=60,
                )
            except requests.RequestException as e:
                last_err = str(e)
                log.debug("  PDF request error (attempt %d): %s", attempt + 1, e)
                continue

            content = pdf_resp.content
            if pdf_resp.status_code in TRANSIENT_STATUSES:
                last_err = f"HTTP {pdf_resp.status_code} on the PDF"
                continue
            if pdf_resp.status_code != 200:
                raise DocFailure("download_fail", f"HTTP {pdf_resp.status_code}")
            if len(content) == 315:
                raise DocFailure("download_fail", "portal says the file is not found")
            if b"%PDF-" not in content[:1024]:
                raise DocFailure("bad_format", f"not a PDF: {content[:40]!r}")
            self._since_refresh += 1
            return content

        raise DocFailure("download_fail",
                         f"gave up after {PDF_DL_RETRIES} attempts: {last_err}")

    # ── one judgment ───────────────────────────────────────────────────────────

    def _process(self, j: Judgment, row_pos: int) -> str:
        """Returns "skipped", "downloaded" or "backfilled". Raises DocFailure."""
        if j.error:
            raise DocFailure("parse_fail", j.error, permanent=True)

        self._sync_year(j.year)
        pdf_path = find_doc(self.conn, self.dataset, j.key)
        app_path = find_doc(self.app_conn, self.app_dataset, j.key)
        error_page = bool(pdf_path) and self._is_error_page(pdf_path)
        if error_page:
            # An earlier run stored the portal's error page as the PDF (and an
            # app/ doc without text): fetch it again and replace both.
            log.warning("  stored PDF is an error page, fetching again: %s", pdf_path)
            app_path = None
        elif pdf_path and app_path:
            return "skipped"
        if self.dry_run:
            log.debug("  [dry-run] would fetch %s", j.key)
            return "downloaded"

        stem = j.key.split("/", 1)[1]
        pdf_rel = pdf_path or (
            f"year={j.year}/court={self.court_s3}/bench={j.bench}/"
            f"{Path(j.fragment).name}")

        # An earlier pipeline may have stored the PDF but never built the doc.
        data = None
        if pdf_path and self.reader and not error_page:
            data = self._stored_pdf(pdf_rel)
        backfill = data is not None
        if data is None:
            data = self._download_pdf(j.fragment, row_pos)

        problem, text = _inspect_pdf(data)
        if problem in ("bad_format", "truncated_pdf"):
            raise DocFailure(problem, f"{len(data)} bytes")

        if not backfill:
            self._upload(self.adls_prefix, pdf_rel, data, self.conn,
                         self.dataset, "upload_fail")
            self.stats["uploaded"] += 1

        if not app_path:
            if problem:
                # The PDF is kept; an empty doc would only be dropped by Stage B.
                raise DocFailure(problem, pdf_rel, permanent=True)
            parts = dict(p.split("=", 1) for p in pdf_rel.split("/") if "=" in p)
            doc = _build_app_doc(
                pdf_stem=stem,
                year=int(parts.get("year", j.year)),
                court_s3=self.court_s3,
                bench=parts.get("bench", j.bench),
                court_code=self.court_code,
                court_name=self.court_name,
                raw_html=j.html,
                text=text,
                decision_date=j.decision_date,
            )
            self._upload(self.app_prefix, pdf_rel.rsplit(".", 1)[0] + ".json",
                         json.dumps(doc, ensure_ascii=False).encode("utf-8", "replace"),
                         self.app_conn, self.app_dataset, "app_upload_fail")
            self.stats["app_uploaded"] += 1

        return "backfilled" if backfill else "downloaded"

    def _handle(self, j: Judgment, row_pos: int) -> bool:
        """Process one judgment and record the outcome. False if interrupted."""
        if self._statuses.get(j.key) == "dead":
            self.stats["parked"] += 1
            # Still missing: a parked judgment counts against its month.
            if _STAT_FOR_REASON.get(self._dead.get(j.key, ""), "errors") != "no_text":
                self.lost += 1
            return True
        try:
            outcome = self._process(j, row_pos)
        except (StorageUnavailable, PortalAbort):
            raise
        except Exception as e:
            if self._stop.is_set():
                return False   # cut short by shutdown: not the judgment's fault
            failure = e if isinstance(e, DocFailure) else DocFailure(
                "error", f"{type(e).__name__}: {e}")
            if not isinstance(e, DocFailure):
                log.error("  unexpected error on %s", j.key, exc_info=True)
            bucket = _STAT_FOR_REASON.get(failure.reason, "errors")
            self.stats[bucket] += 1
            if bucket != "no_text":   # a scan is stored and waits for OCR
                self.lost += 1
            if not self.dry_run:
                attempts, status = record_failure(
                    self.conn, j.key, self.court_code, j.bench, j.decision_date or self._month,
                    failure.reason, failure.detail, j.html,
                    failure.permanent, self.max_attempts)
                self._statuses[j.key] = status
                log.warning("  %s %s (attempt %d, %s): %s", j.key, failure.reason,
                            attempts, "parked" if status == "dead" else "will retry",
                            failure.detail)
        else:
            self.stats[outcome] += 1
            if j.key in self._statuses and not self.dry_run:
                clear_failure(self.conn, j.key)
                del self._statuses[j.key]
            if outcome != "skipped":
                self._completed += 1
        return True

    # ── search ─────────────────────────────────────────────────────────────────

    def _ensure_session(self) -> None:
        if not self._ready:
            self.session.init()
            self.session.refresh_token()
            self._ready = True

    def _search(self, payload: dict) -> Optional[list]:
        """One page of results. None if interrupted; SearchError after retries."""
        last_err = ""
        for attempt in range(SEARCH_RETRIES):
            if attempt and self._stop.wait(min(60, 2 ** attempt)):
                return None
            if self._stop.is_set():
                return None
            try:
                self._ensure_session()
                payload.setdefault("app_token", self.session.app_token)
                resp = self.session.request_api("POST", SEARCH_URL, payload)
                if resp.status_code != 200:
                    raise ValueError(f"HTTP {resp.status_code}")
                rd = resp.json()
                if not isinstance(rd, dict):
                    raise ValueError("answer is not a JSON object")
                if rd.get("session_expire") == "Y":
                    self._ready = False
                    payload.pop("app_token", None)
                    raise ValueError("session expired")
                report = rd.get("reportrow")
                if not isinstance(report, dict) or not isinstance(report.get("aaData"), list):
                    # Never read "no results" into an answer without a result list.
                    raise ValueError(f"no result list: {rd.get('errormsg') or sorted(rd)}")
                total = _announced_total(report)
                if total is not None:
                    self._total_given = True
                    self._announced = max(self._announced, total)
                return report["aaData"]
            except PortalAbort:
                raise
            except Exception as e:
                if self._stop.is_set():
                    return None
                last_err = str(e)
                log.warning("  [%s] search attempt %d/%d failed: %s",
                            self.court_code, attempt + 1, SEARCH_RETRIES, e)
        raise SearchError(
            f"search failed for {self.court_code} after {SEARCH_RETRIES} attempts: {last_err}")

    def walk(self, from_date: str, to_date: str) -> bool:
        """Process every result of one date window.

        True only if the results were walked to the end. False if interrupted.
        Raises if the search or storage fails.
        """
        log.info("  court=%s  %s to %s  dist_code=%s",
                 self.court_code, from_date, to_date, self.dist_code or "all")
        self._statuses = failure_statuses(self.conn, self.court_code)
        self._dead = dead_reasons(self.conn, self.court_code)
        self.missing = self._announced = self.walked = self.lost = 0
        self.empty_unconfirmed = False
        self._total_given = False
        self._month = from_date[:7]

        payload = _parse_search_payload()
        del payload["app_token"]
        payload["from_date"]      = from_date
        payload["to_date"]        = to_date
        payload["state_code"]     = self.court_code
        payload["iDisplayLength"] = str(PAGE_SIZE)
        payload["iDisplayStart"]  = "0"
        if self.dist_code is not None:
            payload["dist_code"] = self.dist_code

        previous_page: tuple = ()
        results_since_log = 0

        while not self._stop.is_set():
            rows = self._search(payload)
            if rows is None:
                return False
            if not rows:
                got = int(payload["iDisplayStart"])
                # Nothing at all and no total to say so: an answer that only
                # looks like a search, not proof that the month is empty.
                self.empty_unconfirmed = got == 0 and not self._total_given
                self.missing = max(0, self._announced - got)
                if self.missing:
                    log.error("  [%s] %s to %s: only %d of %d announced results",
                              self.court_code, from_date, to_date, got,
                              self._announced)
                return True

            judgments = [self._identify(row, to_date) for row in rows]
            keys = tuple(j.key for j in judgments)
            if keys == previous_page:
                raise SearchError(
                    f"{self.court_code}: the portal returned the same page twice")

            refreshed = False
            for idx, j in enumerate(judgments):
                if self._stop.is_set():
                    return False
                if j.key in self.seen:
                    continue
                self.stats["results"] += 1
                self.walked           += 1
                results_since_log     += 1
                if not self._handle(j, idx):
                    return False
                self.seen.add(j.key)

                if self._upload_streak >= MAX_UPLOAD_STREAK:
                    raise StorageUnavailable(
                        f"{self._upload_streak} uploads in a row failed")
                if self.limit and self._completed >= self.limit:
                    log.info("  [%s] --limit %d reached, stopping",
                             self.court_code, self.limit)
                    self._stop.set()
                    return False
                if self._since_refresh >= NO_CAPTCHA_BATCH:
                    self._since_refresh = 0
                    self.stats["session_refreshes"] += 1
                    log.debug("  session refresh after %d downloads", NO_CAPTCHA_BATCH)
                    self.session.init()
                    payload["app_token"] = self.session.app_token
                    refreshed = True
                    break  # re-fetch same page with fresh session

            if not refreshed:
                previous_page = keys
                self.stats["pages"] += 1
                payload["sEcho"]         = str(int(payload.get("sEcho", 1)) + 1)
                payload["iDisplayStart"] = str(
                    int(payload["iDisplayStart"]) + len(rows))

            if results_since_log >= PROGRESS_INTERVAL:
                results_since_log = 0
                self.log_summary("progress")

        return False

    def log_summary(self, label: str = "done") -> None:
        s = self.stats
        log.info(
            "  %s [%s]: pages=%d results=%d dl=%d skip=%d "
            "dl_fail=%d parse_fail=%d up=%d up_fail=%d refreshes=%d "
            "backfill=%d no_text=%d parked=%d storage_fail=%d errors=%d",
            label, self.court_code, s["pages"], s["results"], s["downloaded"],
            s["skipped"], s["download_fail"], s["parse_fail"], s["uploaded"],
            s["upload_fail"] + s["app_upload_fail"], s["session_refreshes"],
            s["backfilled"], s["no_text"], s["parked"], s["storage_fail"],
            s["errors"],
        )
