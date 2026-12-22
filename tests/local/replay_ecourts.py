"""
Offline replay of judgments.ecourts.gov.in for the HC scraper (no live portal, no CAPTCHA solving).

Feeds pipelines/scrape/hc/run.py real eCourts result cards (the `raw_html` column of the
S3 metadata parquet) and the matching PDFs, then runs the scraper's real main().

    python tests/local/replay_ecourts.py --parquet <metadata.parquet> --pdf-dir <dir> \
        --app-db <tmp upload_tracker.db> [--page-size 10] -- --court 11~24 --start-date ... --end-date ...

Injected faults (to exercise retry paths):
  * first search call answers {"errormsg": ...}  -> scraper must refresh token and retry
  * the PDF for --bad-pdf <stem> comes back as a 315-byte body -> must count as download_fail
Any request to a host other than the portal raises, so nothing leaves the machine.
"""

import argparse
import itertools
import json
import sys
import threading
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from requests.cookies import cookiejar_from_dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HOST = "judgments.ecourts.gov.in"


def _resp(url, status=200, body=b"", ctype="application/json", cookies=None):
    r = requests.models.Response()
    r.status_code = status
    r._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    r.headers["Content-Type"] = ctype
    r.url = url
    r.encoding = "utf-8"
    r.cookies = cookiejar_from_dict(cookies or {})
    return r


class FakePortal:
    def __init__(self, rows, pdf_dir: Path, bad_pdf: str):
        self.rows = rows  # list of (decision_date: datetime, html, fragment)
        self.pdf_dir = pdf_dir
        self.bad_pdf = bad_pdf
        self.tok = itertools.count(1)
        self.lock = threading.Lock()
        self.search_calls = 0
        self.stats = {"init": 0, "captcha_img": 0, "token": 0, "search": 0, "pdf_link": 0, "pdf_get": 0}

    def _token(self):
        return f"tok{next(self.tok)}"

    @staticmethod
    def _date(s):
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                return datetime.strptime(s, fmt)
            except (ValueError, TypeError):
                pass
        raise ValueError(f"unparseable date {s!r}")

    def handle(self, method, url, data=None, **kw):
        u = urlparse(url)
        if u.hostname != HOST:
            raise RuntimeError(f"replay: blocked non-portal request {method} {url}")
        q, data = u.query, (data or {})
        with self.lock:
            if method == "GET" and u.path == "/pdfsearch/" and not q:
                self.stats["init"] += 1
                return _resp(url, body=b"<html></html>", ctype="text/html",
                             cookies={"JUDGEMENTSSEARCH_SESSID": f"sess{next(self.tok)}", "JSESSION": "js"})
            if "securimage_show" in u.path:
                self.stats["captcha_img"] += 1
                return _resp(url, body=b"\x89PNG fake", ctype="image/png")
            if q == "p=pdf_search/checkCaptcha":
                self.stats["token"] += 1
                return _resp(url, body={"app_token": self._token()})
            if q == "p=pdf_search/home/":
                self.stats["search"] += 1
                self.search_calls += 1
                if self.search_calls == 1:
                    return _resp(url, body={"errormsg": "Invalid Captcha", "app_token": self._token()})
                lo, hi = self._date(data["from_date"]), self._date(data["to_date"])
                hits = [r for r in self.rows if lo <= r[0] <= hi]
                start, n = int(data["iDisplayStart"]), int(data["iDisplayLength"])
                page = [[str(i), html] for i, (_, html, _) in enumerate(hits[start:start + n], start)]
                return _resp(url, body={"reportrow": {"aaData": page, "iTotalRecords": len(hits)},
                                        "app_token": self._token()})
            if q == "p=pdf_search/openpdfcaptcha":
                self.stats["pdf_link"] += 1
                stem = Path(data["path"]).stem
                return _resp(url, body={"outputfile": f"/pdfsearch/tmp/{stem}.pdf", "app_token": self._token()})
            if u.path.startswith("/pdfsearch/tmp/"):
                self.stats["pdf_get"] += 1
                stem = Path(u.path).stem
                if stem == self.bad_pdf:
                    return _resp(url, body=b"x" * 315, ctype="text/html")
                p = self.pdf_dir / f"{stem}.pdf"
                if not p.exists():
                    return _resp(url, status=404, body=b"x" * 315, ctype="text/html")
                return _resp(url, body=p.read_bytes(), ctype="application/pdf")
        raise RuntimeError(f"replay: unhandled portal request {method} {url}")


def main():
    if "--" not in sys.argv:
        sys.exit("usage: replay_ecourts.py <replay opts> -- <scraper args>")
    i = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--pdf-dir", required=True, type=Path)
    ap.add_argument("--app-db", required=True)
    ap.add_argument("--page-size", type=int, default=None)
    ap.add_argument("--bad-pdf", default="")
    a = ap.parse_args(sys.argv[1:i])

    df = pd.read_parquet(a.parquet)
    rows = sorted(
        (pd.Timestamp(r.decision_date).to_pydatetime(), r.raw_html, r.pdf_link)
        for r in df.itertuples() if isinstance(r.raw_html, str)
    )
    portal = FakePortal(rows, a.pdf_dir, a.bad_pdf)

    requests.request = lambda method, url, **kw: portal.handle(method.upper(), url, **kw)
    requests.get = lambda url, **kw: portal.handle("GET", url, **kw)
    requests.post = lambda url, data=None, **kw: portal.handle("POST", url, data=data, **kw)

    import pipelines.scrape.hc.session as session
    import pipelines.scrape.hc.downloader as downloader
    import pipelines.scrape.hc.run as run

    session._solve_captcha_image = lambda b: "abc123"
    if a.page_size:
        downloader.PAGE_SIZE = a.page_size
    run.APP_DB_PATH = Path(a.app_db)

    sys.argv = ["run.py"] + sys.argv[i + 1:]
    code = 0
    try:
        run.main()
    except SystemExit as e:
        code = e.code or 0
    print("[replay] portal calls:", json.dumps(portal.stats), flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
