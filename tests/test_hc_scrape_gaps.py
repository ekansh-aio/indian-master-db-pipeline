"""Offline tests: the HC scraper must not lose judgments without saying so.

A fake portal answers searches; storage is a callable that records uploads and
the tracker is a temporary SQLite DB. Nothing real is contacted.

  python -m unittest tests.test_hc_scrape_gaps
"""

import logging
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import fitz

from pipelines.scrape.hc import downloader, tracker
from pipelines.scrape.hc import run as hc_run
from pipelines.scrape.hc.storage_index import Dataset, StorageIndex

APP = "app/High_Court_Judgements"
PDF = "pdf/High_Court_Judgements"
ENGLISH = ("In the High Court of Judicature. This petition is filed by the petitioner "
           "for the grant of bail in the case. The respondent is present in court. ") * 3
GARBLED = "!\"#$ %&'( )*+, -./0 !!## $$%% &&'' (()) ++,, --.. " * 5


def pdf(text=""):
    doc = fitz.open()
    doc.new_page().insert_textbox((40, 40, 550, 800), text)
    return doc.tobytes()


def stem(n):
    return f"ABCD01{n:06d}2024_1_2024-01-05"


def card(n):
    return [1, f"<button onclick=\"javascript:open_pdf('0','','cnrorders/hcbench"
               f"/orders/{stem(n)}.pdf#page=1')\">A v B</button>"]


class Base(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.conn = tracker.get_conn(Path(tmp.name) / "pdf.db")
        self.app_conn = tracker.get_conn(Path(tmp.name) / "app.db")
        self.addCleanup(self.conn.close)
        self.addCleanup(self.app_conn.close)
        self.uploads = {}

    def scraper(self, rows, total: "str | None" = "count", download=None):
        """A CourtScraper over a fake portal listing rows, announcing total."""
        s = downloader.CourtScraper(
            court_code="1~1", court_name="Test HC", conn=self.conn,
            app_conn=self.app_conn, adls_prefix=PDF, app_prefix=APP,
            uploader=lambda path, data: self.uploads.__setitem__(path, data) or "",
            captcha_model_path=Path("unused"))
        s._ready = True

        def request(method, url, payload):
            at = int(payload["iDisplayStart"])
            report = {"aaData": rows[at:at + int(payload["iDisplayLength"])]}
            if total is not None:
                report["iTotalRecords"] = len(rows) if total == "count" else total
            return SimpleNamespace(status_code=200, json=lambda: {"reportrow": report})

        s.session = MagicMock()
        s.session.request_api = request
        s._download_pdf = MagicMock(side_effect=download or (lambda frag, pos: pdf(ENGLISH)))
        return s

    def scrape(self, s):
        hc_run._scrape_court("1~1", [s], self.conn, "2024-01-01", "2024-01-31",
                             False, True, "")

    def done(self):
        return self.conn.execute("SELECT COUNT(*) FROM windows_done").fetchone()[0]


class MonthCompletenessTests(Base):
    def test_a_portal_change_that_breaks_every_row_is_not_a_finished_month(self):
        rows = [[1, f"<div>new layout {n}</div>"] for n in range(20)]
        for _ in range(2):   # rows parked on the first run still count on the next
            with self.assertRaises(downloader.SearchError):
                self.scrape(self.scraper(rows))
            self.assertEqual(self.done(), 0)

    def test_many_failed_downloads_fail_the_month(self):
        bad = {stem(n) for n in range(6)}

        def download(fragment, pos):
            return b"<html>error</html>" if Path(fragment).stem in bad else pdf(ENGLISH)

        with self.assertRaises(downloader.SearchError):
            self.scrape(self.scraper([card(n) for n in range(100)], download=download))
        self.assertEqual(self.done(), 0)

    def test_a_few_failed_downloads_are_retried_without_failing_the_month(self):
        def download(fragment, pos):
            return b"<html>error</html>" if Path(fragment).stem == stem(0) else pdf(ENGLISH)

        self.scrape(self.scraper([card(n) for n in range(100)], download=download))
        self.assertEqual(self.done(), 1)
        self.assertEqual(len(tracker.pending_failures(self.conn, "1~1")), 1)

    def test_parked_judgments_count_against_their_month(self):
        for n in range(6):
            tracker.record_failure(self.conn, f"1_1/{stem(n)}", "1~1", "hcbench",
                                   "2024-01-05", "download_fail", "", "", True, 3)
        with self.assertRaises(downloader.SearchError):
            self.scrape(self.scraper([card(n) for n in range(10)]))
        self.assertEqual(self.done(), 0)

    def test_scans_waiting_for_ocr_do_not_fail_the_month(self):
        s = self.scraper([card(n) for n in range(10)], download=lambda f, p: pdf())
        self.scrape(s)
        self.assertEqual((self.done(), s.stats["no_text"]), (1, 10))
        # met again, now parked, they still do not count
        self.scrape(self.scraper([card(n) for n in range(10)], download=lambda f, p: pdf()))
        self.assertEqual(self.done(), 1)

    def test_an_empty_answer_without_a_total_is_not_an_empty_month(self):
        with self.assertRaises(downloader.SearchError):
            self.scrape(self.scraper([], total=None))
        self.assertEqual(self.done(), 0)

    def test_an_empty_month_the_portal_confirms_is_finished(self):
        self.scrape(self.scraper([], total="0"))
        self.assertEqual(self.done(), 1)


class LateJudgmentTests(Base):
    def settled(self, walked_on, today):
        tracker.mark_window_done(self.conn, "1~1", "2024-01-01", "2024-01-31",
                                 completed_on=walked_on)
        return tracker.window_settled(self.conn, "1~1", "2024-01-01", "2024-01-31",
                                      14, 365, 30, today=today)

    def test_a_recent_month_is_searched_again_every_30_days(self):
        self.assertTrue(self.settled("2024-02-20", today="2024-03-10"))
        self.assertFalse(self.settled("2024-02-20", today="2024-03-25"))

    def test_a_month_walked_a_year_after_it_ended_is_final(self):
        self.assertTrue(self.settled("2025-02-01", today="2026-12-01"))

    def test_callers_without_a_recheck_keep_the_old_rule(self):   # SC ingest
        tracker.mark_window_done(self.conn, "1~1", "2024-01-01", "2024-01-31",
                                 completed_on="2024-02-20")
        self.assertTrue(tracker.window_settled(
            self.conn, "1~1", "2024-01-01", "2024-01-31", 14))

    def test_an_automatic_run_reaches_back_to_the_months_due(self):
        tracker.mark_window_done(self.conn, "1~1", "2008-01-01",
                                 date.today().isoformat(), first="2008-01-01")
        start = hc_run._resolve_start_date("1~1", self.conn, None)
        self.assertLessEqual(start, (date.today() - timedelta(
            days=hc_run.RECHECK_FOR_DAYS)).isoformat())

    def test_a_judgment_published_late_is_picked_up_on_the_recheck(self):
        today = date.today()
        first = (today.replace(day=1) - timedelta(days=1)).replace(day=1)  # last month
        last = today.replace(day=1) - timedelta(days=1)
        tracker.mark_window_done(self.conn, "1~1", first.isoformat(), last.isoformat(),
                                 completed_on=(today - timedelta(days=40)).isoformat())
        s = self.scraper([card(1)])
        hc_run._scrape_court("1~1", [s], self.conn, first.isoformat(), last.isoformat(),
                             False, False, "")
        self.assertEqual(s.stats["downloaded"], 1)


class StoredFileTests(Base):
    def test_garbled_text_is_kept_for_ocr_not_stored_as_text(self):
        s = self.scraper([card(1)], download=lambda f, p: pdf(GARBLED))
        self.scrape(s)
        self.assertEqual([p.startswith(PDF) for p in self.uploads], [True])
        self.assertEqual(self.conn.execute("SELECT reason FROM failures").fetchone()[0],
                         "garbled_text")

    def stored(self, size):
        rel = f"year=2024/court=1_1/bench=hcbench/{stem(1)}"
        tracker.file_insert(self.conn, rel + ".pdf", "HC_Scraped", size, "")
        tracker.file_insert(self.app_conn, rel + ".json", "High_Court_Judgements", 2600, "")
        return rel

    def test_a_stored_error_page_is_fetched_again_and_replaced(self):
        rel = self.stored(300)
        s = self.scraper([card(1)], download=lambda f, p: pdf(ENGLISH * 3))
        s.reader = lambda path: b"<html>Error</html>"
        self.scrape(s)
        self.assertEqual(set(self.uploads), {f"{PDF}/{rel}.pdf", f"{APP}/{rel}.json"})
        self.assertIn(b"High Court", self.uploads[f"{APP}/{rel}.json"])
        self.assertEqual(tracker.file_size(self.conn, rel + ".pdf"),
                         len(self.uploads[f"{PDF}/{rel}.pdf"]))
        self.uploads.clear()
        self.scrape(self.scraper([card(1)]))   # now a real PDF: skipped
        self.assertEqual(self.uploads, {})

    def test_a_small_real_pdf_is_not_fetched_again(self):
        self.stored(900)
        s = self.scraper([card(1)])
        s.reader = lambda path: pdf("short")
        self.scrape(s)
        self.assertEqual((self.uploads, s.stats["skipped"]), ({}, 1))

    def test_a_file_of_unknown_size_is_not_fetched_again(self):
        self.stored(0)
        s = self.scraper([card(1)])
        self.scrape(s)
        self.assertEqual((self.uploads, s.stats["skipped"]), ({}, 1))

    def test_a_listing_records_file_sizes(self):
        listed = [SimpleNamespace(name=f"{PDF}/year=2024/court=1_1/bench=b/{n}.pdf",
                                  is_directory=False, content_length=size)
                  for n, size in (("a", 300), ("b", 90000))]
        tracker.file_insert(self.conn, "year=2024/court=1_1/bench=b/b.pdf", "P", 0, "")
        fs = SimpleNamespace(get_paths=lambda path, recursive=True: listed)
        index = StorageIndex([Dataset(self.conn, "P", PDF, ".pdf", "c", year_relative=False)])
        index.ensure_synced(fs, 2024, force=True)
        self.assertEqual([tracker.file_size(self.conn, f"year=2024/court=1_1/bench=b/{n}.pdf")
                          for n in "ab"], [300, 90000])


if __name__ == "__main__":
    unittest.main()
