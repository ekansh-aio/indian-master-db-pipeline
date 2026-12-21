"""Offline tests for the Supreme Court website source."""

import json
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pipelines.scrape.hc.pacer import PACER
from pipelines.scrape.sc import my_source
from pipelines.scrape.sc.source import Record, StopRun

ROW = """
<tr class="odd"><td>1</td><td>
<select name="language"><option value="">English</option><option value="PUN">Punjabi</option></select>
<button type="button" role="link" onclick="javascript:open_pdf('0','2025','2025_5_275_330','2025INSC555');">
<strong>STATE OF UP vs RAM PRAKASH</strong><input type="hidden" id="cnr" value="ESCR010001462025">
</button><br><strong>Coram : DIPANKAR DATTA</strong><br>
<strong> Decision Date : <font color="green">23-04-2025</font> | Case No : CIVIL APPEAL No. 14724/2024 |
Disposal Nature : <font color="green">Dismissed</font></strong>
</td></tr>
"""


def _response(*, cookies=None, content=b"", status=200, data=None):
    text = (json.dumps(data) if data is not None
            else content.decode("utf-8", "replace") if isinstance(content, bytes)
            else str(content))
    return SimpleNamespace(
        status_code=status,
        cookies=cookies or {},
        content=content,
        text=text,
        json=lambda: data if data is not None else {},
    )


class MySourceTests(unittest.TestCase):
    def test_search_and_fetch(self):
        pages = [0]

        def fake_send(_fn, *args, **kwargs):
            method, url = (args[0], args[1]) if len(args) > 1 else ("GET", args[0])
            if url.endswith("/scrsearch/"):
                return _response(cookies={"SCR_SESSID": "sess1", "JSESSION": "tok1"})
            if "securimage_show" in url:
                return _response(content=b"captcha")
            if "checkCaptcha" in url:
                return _response()
            if "pdf_search/home/" in url:
                rows = [["1", ROW]] if pages[0] == 0 else []
                pages[0] += 1
                return _response(data={"reportrow": {"aaData": rows}})
            if "openpdfcaptcha" in url:
                return _response(data={"outputfile": "/scrsearch/tmp/abc.pdf"})
            if "/scrsearch/tmp/" in url:
                return _response(content=b"%PDF-1.4 fake judgment")
            self.fail(f"unexpected request: {method} {url}")

        with patch.object(my_source, "MODEL_PATH", Path(__file__)), \
             patch.object(my_source, "_load_captcha_model"), \
             patch.object(my_source, "_solve_captcha_image", return_value="abcdef"), \
             patch.object(PACER, "hold"), \
             patch.object(PACER, "send", side_effect=fake_send):
            source = my_source.MySource()
            records = list(source.search(date(2025, 4, 1), date(2025, 4, 30)))

            self.assertEqual(len(records), 2)
            english, punjabi = records
            self.assertEqual(english.key, "2025_5_275_330")
            self.assertEqual(english.year, 2025)
            self.assertEqual(english.decision_date, "2025-04-23")
            self.assertEqual(english.cnr, "ESCR010001462025")
            self.assertEqual(english.disposal_nature, "Dismissed")
            self.assertEqual(english.language, "english")
            self.assertEqual(punjabi.key, "2025_5_275_330_PUN")
            self.assertEqual(punjabi.language, "regional")
            self.assertEqual(punjabi.ref["lang"], "PUN")

            self.assertEqual(source.fetch(english), b"%PDF-1.4 fake judgment")

    def test_captcha_is_resolved_after_20_documents(self):
        def fake_send(_fn, *args, **kwargs):
            url = args[0] if len(args) == 1 else args[1]
            if url.endswith("/scrsearch/"):
                return _response(cookies={"SCR_SESSID": "sess1", "JSESSION": "tok1"})
            if "securimage_show" in url:
                return _response(content=b"captcha")
            if "checkCaptcha" in url:
                return _response()
            if "openpdfcaptcha" in url:
                return _response(data={"outputfile": "/scrsearch/tmp/abc.pdf"})
            if "/scrsearch/tmp/" in url:
                return _response(content=b"%PDF-1.4 fake judgment")
            self.fail(f"unexpected request: {url}")

        record = Record(key="2025_1_1_1", year=2025, ref={
            "val": "0", "path": "2025_1_1_1", "citation_year": "2025",
            "nc_display": "2025INSC1", "lang": "",
        })
        with patch.object(my_source, "MODEL_PATH", Path(__file__)), \
             patch.object(my_source, "_load_captcha_model"), \
             patch.object(my_source, "_solve_captcha_image", return_value="abcdef"), \
             patch.object(PACER, "hold"), \
             patch.object(PACER, "send", side_effect=fake_send):
            source = my_source.MySource()
            with patch.object(source, "init_session", wraps=source.init_session) as init, \
                 patch.object(source, "refresh_token", wraps=source.refresh_token) as refresh:
                source._fetches = 20
                self.assertEqual(source.fetch(record), b"%PDF-1.4 fake judgment")
                init.assert_called_once_with()
                refresh.assert_called_once_with()

    def test_empty_pdf_is_retried_with_a_fresh_captcha(self):
        gets = [0]

        def fake_send(_fn, *args, **kwargs):
            url = args[0] if len(args) == 1 else args[1]
            if url.endswith("/scrsearch/"):
                return _response(cookies={"SCR_SESSID": "sess1", "JSESSION": "tok1"})
            if "securimage_show" in url:
                return _response(content=b"captcha")
            if "checkCaptcha" in url:
                return _response()
            if "openpdfcaptcha" in url:
                return _response(data={"outputfile": "/scrsearch/tmp/abc.pdf"})
            if "/scrsearch/tmp/" in url:
                gets[0] += 1
                body = b"" if gets[0] == 1 else b"%PDF-1.4 fake judgment"
                return _response(content=body)
            self.fail(f"unexpected request: {url}")

        record = Record(key="2025_1_1_1", year=2025, ref={"path": "2025_1_1_1"})
        with patch.object(my_source, "MODEL_PATH", Path(__file__)), \
             patch.object(my_source, "_load_captcha_model"), \
             patch.object(my_source, "_solve_captcha_image", return_value="abcdef"), \
             patch.object(PACER, "hold"), \
             patch.object(PACER, "send", side_effect=fake_send):
            source = my_source.MySource()
            with patch.object(source, "refresh_token", wraps=source.refresh_token) as refresh:
                self.assertEqual(source.fetch(record), b"%PDF-1.4 fake judgment")
                refresh.assert_called_once_with()
        self.assertEqual(gets[0], 2)

    def test_repeated_empty_pdf_stops_without_parking_a_failure(self):
        def fake_send(_fn, *args, **kwargs):
            url = args[0] if len(args) == 1 else args[1]
            if url.endswith("/scrsearch/"):
                return _response(cookies={"SCR_SESSID": "sess1", "JSESSION": "tok1"})
            if "securimage_show" in url:
                return _response(content=b"captcha")
            if "checkCaptcha" in url:
                return _response()
            if "openpdfcaptcha" in url:
                return _response(data={"outputfile": "/scrsearch/tmp/abc.pdf"})
            if "/scrsearch/tmp/" in url:
                return _response(content=b"")
            self.fail(f"unexpected request: {url}")

        record = Record(key="2025_1_1_1", year=2025, ref={"path": "2025_1_1_1"})
        with patch.object(my_source, "MODEL_PATH", Path(__file__)), \
             patch.object(my_source, "_load_captcha_model"), \
             patch.object(my_source, "_solve_captcha_image", return_value="abcdef"), \
             patch.object(PACER, "hold"), \
             patch.object(PACER, "send", side_effect=fake_send):
            with self.assertRaises(StopRun):
                my_source.MySource().fetch(record)
            self.assertEqual(PACER.hold.call_count, 3)

    def test_missing_model_stops_the_run(self):
        with patch.object(my_source, "MODEL_PATH", Path("missing-captcha.onnx")):
            with self.assertRaises(StopRun):
                my_source.MySource()


if __name__ == "__main__":
    unittest.main()
