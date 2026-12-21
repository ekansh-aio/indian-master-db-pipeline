"""Supreme Court website source for pipelines/scrape/sc/run.py --source mine.

Search/fetch logic adapted from vanga/indian-supreme-court-judgments (CC-BY-4.0):
https://github.com/vanga/indian-supreme-court-judgments
The CAPTCHA model is that project's src/captcha_solver/captcha.onnx; put it in
assets/captcha.onnx next to this file (gitignored, ~95 MB).
"""

import logging
import re
import urllib.parse
from datetime import date, datetime
from pathlib import Path
from typing import Iterator

import requests
from bs4 import BeautifulSoup
from lxml import html as LH

from pipelines.scrape.hc.pacer import PACER
from pipelines.scrape.hc.session import _load_captcha_model, _solve_captcha_image
from pipelines.scrape.sc.source import JudgmentSource, Record, SourceError, StopRun

log = logging.getLogger("sc.source.mine")

ROOT_URL = "https://scr.sci.gov.in"
SEARCH_URL = f"{ROOT_URL}/scrsearch/?p=pdf_search/home/"
CAPTCHA_URL = f"{ROOT_URL}/scrsearch/vendor/securimage/securimage_show.php"
CAPTCHA_TOKEN_URL = f"{ROOT_URL}/scrsearch/?p=pdf_search/checkCaptcha"
PDF_LINK_URL = f"{ROOT_URL}/scrsearch/?p=pdf_search/openpdfcaptcha"
PDF_LINK_URL_WO = f"{ROOT_URL}/scrsearch/?p=pdf_search/openpdf"
MODEL_PATH = Path(__file__).parent / "assets" / "captcha.onnx"

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36"
)
_SEARCH_TEMPLATE = (
    "&sEcho=1&iColumns=2&sColumns=,&iDisplayStart=0&iDisplayLength=10"
    "&mDataProp_0=0&sSearch_0=&bRegex_0=false&bSearchable_0=true&bSortable_0=true"
    "&mDataProp_1=1&sSearch_1=&bRegex_1=false&bSearchable_1=true&bSortable_1=true"
    "&sSearch=&bRegex=false&iSortCol_0=0&sSortDir_0=asc&iSortingCols=1"
    "&search_txt1=&search_txt2=&search_txt3=&search_txt4=&search_txt5="
    "&pet_res=&state_code=&state_code_li=&dist_code=null&case_no=&case_year="
    "&from_date=&to_date=&judge_name=&reg_year=&fulltext_case_type=&act="
    "&judge_txt=&act_txt=&section_txt=&judge_val=&act_val=&year_val=&judge_arr="
    "&flag=&disp_nature=&search_opt=PHRASE&date_val=ALL&fcourt_type=3"
    "&citation_yr=&citation_vol=&citation_supl=&citation_page=&case_no1="
    "&case_year1=&pet_res1=&fulltext_case_type1=&citation_keyword=&sel_lang="
    "&proximity=&neu_cit_year=&neu_no=&ncn=&bool_opt=&sort_flg=&ajax_req=true&app_token="
)
PAGE_SIZE = 1000
SESSION_REFRESH_AFTER = 20       # portal allows ~20 PDFs per IP window; refresh early
MAX_RETRIES = 5
EMPTY_PDF_COOLDOWNS = (180, 180, 180)  # seconds; the portal blocks new PDFs for a few minutes
_ONCLICK = re.compile(r"(?:javascript:)?open_pdf\('(.*?)','(.*?)','(.*?)','(.*?)'\)")


def _year_from_path(path: str) -> int:
    parts = path.split("_")
    if parts and parts[0].isdigit() and len(parts[0]) == 4:
        return int(parts[0])
    if len(parts) > 1 and parts[0] == "S" and parts[1].isdigit() and len(parts[1]) == 4:
        return int(parts[1])
    raise SourceError(f"cannot get year from {path!r}", permanent=True)


def _date_of(html_text: str) -> str:
    m = re.search(r"Decision Date\s*:\s*<font[^>]*>\s*(\d{2}-\d{2}-\d{4})", html_text)
    m = m or re.search(r"(\d{2}-\d{2}-\d{4})", html_text)
    if not m:
        return ""
    try:
        return datetime.strptime(m.group(1), "%d-%m-%Y").strftime("%Y-%m-%d")
    except ValueError:
        return ""


def _detail(html_text: str, label: str) -> str:
    m = re.search(rf"{label}\s*:\s*<font[^>]*>\s*([^<]+)", html_text)
    return m.group(1).strip() if m else ""


def _judges(html_text: str) -> str:
    m = re.search(r"Coram\s*:\s*(.*?)<br", html_text, re.S)
    if not m:
        return ""
    return BeautifulSoup(m.group(1), "html.parser").get_text(" ", strip=True)


class MySource(JudgmentSource):
    name = "mine"
    min_interval = 1.0

    def __init__(self):
        if not MODEL_PATH.exists():
            raise StopRun(f"SC CAPTCHA model missing: {MODEL_PATH} (see README)")
        _load_captcha_model(MODEL_PATH)
        self.session_id = None
        self.jsession = None
        self._fetches = 0

    def _cookie(self) -> str:
        return f"JSESSION={self.jsession}; SCR_SESSID={self.session_id}"

    def _headers(self) -> dict:
        return {
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Accept-Language": "en-GB,en-US;q=0.9,en;q=0.8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "Cookie": self._cookie(),
            "DNT": "1",
            "Origin": ROOT_URL,
            "Pragma": "no-cache",
            "Referer": ROOT_URL + "/",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
            "User-Agent": _USER_AGENT,
            "X-Requested-With": "XMLHttpRequest",
        }

    def _update_session(self, response) -> None:
        new = response.cookies.get("SCR_SESSID") or response.cookies.get("PHPSESSID")
        if new:
            self.session_id = new

    def init_session(self) -> None:
        resp = PACER.send(
            requests.get, f"{ROOT_URL}/scrsearch/",
            verify=False, headers={"User-Agent": _USER_AGENT}, timeout=30,
        )
        if resp.status_code != 200:
            raise StopRun(f"session init failed: HTTP {resp.status_code}")
        self.session_id = resp.cookies.get("SCR_SESSID") or resp.cookies.get("PHPSESSID")
        self.jsession = resp.cookies.get("JSESSION")
        if not self.jsession:
            PACER.refused(None, "no JSESSION cookie")
            raise StopRun("no JSESSION cookie — IP may be flagged")
        self._fetches = 0

    def solve_captcha(self, captcha_url: str = CAPTCHA_URL) -> str:
        for _ in range(10):
            resp = PACER.send(
                requests.get, captcha_url,
                headers={"Cookie": self._cookie()}, verify=False, timeout=30,
            )
            text = _solve_captcha_image(resp.content).strip()
            if len(text) == 6:
                return text
        raise SourceError("could not solve CAPTCHA")

    def refresh_token(self) -> None:
        answer = self.solve_captcha()
        resp = self._request(
            "POST", CAPTCHA_TOKEN_URL,
            {"captcha": answer, "search_opt": "PHRASE", "ajax_req": "true"},
        )
        self._update_session(resp)

    def _request(self, method: str, url: str, payload: dict):
        return PACER.send(
            requests.request, method, url, headers=self._headers(), data=payload,
            verify=False, timeout=60, allow_redirects=True,
        )

    def request_api(self, method: str, url: str, payload: dict, _retry: int = 0):
        if not self.jsession or not self.session_id:
            self.init_session()
        resp = self._request(method, url, payload)
        self._update_session(resp)
        try:
            rd = resp.json()
        except ValueError:
            rd = {}

        if url == CAPTCHA_TOKEN_URL:
            return resp

        if "filename" in rd and "securimage_show" in str(rd["filename"]):
            sources = LH.fromstring(str(rd["filename"])).xpath(
                "//img[@id='captcha_image_pdf']/@src")
            if not sources:
                raise SourceError("PDF CAPTCHA image missing")
            payload["captcha1"] = self.solve_captcha(ROOT_URL + sources[0])
            new_resp = self._request("POST", PDF_LINK_URL_WO, payload)
            self._update_session(new_resp)
            return new_resp

        if (rd.get("session_expire") == "Y" or "errormsg" in rd
                or not resp.text.strip()):
            if _retry >= MAX_RETRIES:
                raise StopRun(f"portal kept rejecting requests: {str(rd)[:200]}")
            self.refresh_token()
            return self.request_api(method, url, payload, _retry + 1)

        return resp

    def search(self, from_date: date, to_date: date) -> Iterator[Record]:
        payload = dict(urllib.parse.parse_qs(_SEARCH_TEMPLATE))
        payload = {k: v[0] for k, v in payload.items()}
        payload.update({
            "sEcho": 1, "iDisplayStart": 0, "iDisplayLength": PAGE_SIZE,
            "from_date": from_date.isoformat(), "to_date": to_date.isoformat(),
        })
        while True:
            resp = self.request_api("POST", SEARCH_URL, payload)
            try:
                rd = resp.json()
            except ValueError as e:
                raise SourceError(f"bad search response: {e}") from e
            report = rd.get("reportrow")
            if report is None:
                raise SourceError(f"unexpected search response: {str(rd)[:200]}")
            rows = report.get("aaData") or []
            if not rows:
                return
            for row in rows:
                try:
                    yield from self._parse_row(row)
                except Exception as e:
                    log.warning("skipping unreadable search row: %s", e)
            payload["sEcho"] += 1
            payload["iDisplayStart"] += PAGE_SIZE

    def _parse_row(self, row) -> Iterator[Record]:
        raw = row[1] if isinstance(row, (list, tuple)) and len(row) > 1 else str(row)
        soup = BeautifulSoup(raw, "html.parser")
        button = soup.find("button", {"role": "link"})
        match = _ONCLICK.search(button.get("onclick", "")) if button else None
        if not match:
            raise SourceError("row has no open_pdf button")
        val, citation_year, path, nc_display = match.groups()
        path = path.split("#")[0]
        year = _year_from_path(path)

        select = soup.find("select", {"name": "language"})
        codes = [o.get("value", "") for o in select.find_all("option")] if select else [""]
        cnr = soup.find(id="cnr")
        for code in codes:
            code = code or ""
            english = code.upper() in ("", "EN")
            yield Record(
                key=path if english else f"{path}_{code}",
                year=year,
                title=button.get_text(" ", strip=True)[:300],
                decision_date=_date_of(raw),
                judge=_judges(raw),
                cnr=cnr.get("value", "") if cnr else "",
                disposal_nature=_detail(raw, "Disposal Nature"),
                language="english" if english else "regional",
                extra={"citation_year": citation_year, "nc_display": nc_display,
                       "val": val, "language_code": code.upper() or "EN"},
                ref={"val": val, "path": path, "citation_year": citation_year,
                     "nc_display": nc_display, "lang": code},
            )

    def fetch(self, record: Record) -> bytes:
        ref = record.ref or {}
        if "path" not in ref:
            raise SourceError("record has no PDF path", permanent=True)
        self._fetches += 1
        if self._fetches > SESSION_REFRESH_AFTER:
            log.info("%d judgments fetched; solving CAPTCHA again", SESSION_REFRESH_AFTER)
            self.init_session()
            self.refresh_token()
        payload = {
            "val": ref.get("val", "0"),
            "lang_flg": ref.get("lang", ""),
            "path": ref["path"],
            "citation_year": ref.get("citation_year", ""),
            "fcourt_type": "3",
            "nc_display": ref.get("nc_display", ""),
            "ajax_req": "true",
        }
        for attempt, wait in enumerate((0,) + EMPTY_PDF_COOLDOWNS):
            if wait:
                log.warning("empty PDF for %s; pausing %ds before retry",
                            record.key, wait)
                PACER.hold(wait, f"empty PDF for {record.key}")
            if attempt:
                self.init_session()
                self.refresh_token()
            resp = self.request_api("POST", PDF_LINK_URL, dict(payload))
            try:
                rd = resp.json()
            except ValueError as e:
                raise SourceError(f"bad PDF link response: {e}") from e
            link = rd.get("outputfile")
            if not link:
                raise SourceError(rd.get("message") or "no outputfile in PDF response")
            pdf = PACER.send(
                requests.get, ROOT_URL + link, headers=self._headers(),
                verify=False, timeout=60, allow_redirects=True,
            )
            if pdf.status_code != 200:
                raise SourceError(f"PDF HTTP {pdf.status_code}")
            data = pdf.content
            if data.startswith(b"%PDF-") and len(data) not in (0, 315):
                return data
        # The portal can withhold PDFs for several minutes per IP. After the last
        # cooldown there is nothing left to do inside this run.
        raise StopRun(f"portal returned an empty PDF for {record.key}; start a new run")
