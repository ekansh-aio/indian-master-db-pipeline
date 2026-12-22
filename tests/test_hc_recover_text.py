"""Offline tests of pipelines/scrape/hc/recover_text.py (in-memory storage)."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fitz
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError

from core.pdf_check import looks_garbled, read_pdf_fast
from pipelines.scrape.hc import recover_text as rt
from pipelines.scrape.hc.downloader import _build_app_doc

ENGLISH = ("In the High Court of Judicature. This petition is filed by the petitioner "
           "for the grant of bail in the case. The respondent is present in court. ") * 3
GARBLED = "!\"#$ %&'( )*+, -./0 !!## $$%% &&'' (()) ++,, --.. " * 5
NAMES = {"9~13": "Allahabad High Court"}
INV = "app/High_Court_Judgements/year=2024/_inventory.json"
OTHER = "court=1_1/bench=x/Z.json"


def pdf(text=""):
    doc = fitz.open()
    doc.new_page().insert_textbox((40, 40, 550, 800), text)
    return doc.tobytes()


class FakeFS:
    def __init__(self):
        self.files, self.fail, self.lock = {}, lambda op, name: False, threading.Lock()

    def get_paths(self, path, recursive=True):
        inside = [n for n in sorted(self.files) if n.startswith(path + "/")]
        if not inside:
            raise ResourceNotFoundError("no such folder")
        if recursive:
            return [SimpleNamespace(name=n, is_directory=False,
                                    content_length=len(self.files[n])) for n in inside]
        kids = sorted({path + "/" + n[len(path) + 1:].split("/")[0] for n in inside})
        return [SimpleNamespace(name=k, is_directory=k not in self.files) for k in kids]

    def get_file_client(self, name):
        def download_file():
            if self.fail("read", name):
                raise OSError("storage down")
            if name not in self.files:
                raise ResourceNotFoundError("no such file")
            return SimpleNamespace(readall=lambda: self.files[name])

        def upload_data(data, overwrite=False, **_):
            if self.fail("write", name):
                raise OSError("storage down")
            with self.lock:
                if name in self.files and not overwrite:
                    raise ResourceExistsError("exists")
                self.files[name] = data
        return SimpleNamespace(download_file=download_file, upload_data=upload_data)


class RecoverTests(unittest.TestCase):
    def setUp(self):
        self.fs = FakeFS()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.problems = rt.Problems(Path(tmp.name) / "p.db")
        self.addCleanup(self.problems.close)
        rt.log.setLevel("CRITICAL")
        self.addCleanup(rt.log.setLevel, "NOTSET")

    def add(self, n, data=None, court="9_13", bench="b1"):
        rel = f"year=2024/court={court}/bench={bench}/UPHC01{n:06d}2024_1_2024-02-03"
        self.fs.files[f"{rt.PDF_ROOT}/{rel}.pdf"] = pdf(ENGLISH) if data is None else data
        return rel

    def set_inventory(self, *files):
        self.fs.files[INV] = json.dumps({"files": list(files)}).encode()

    def inventory(self):
        return json.loads(self.fs.files[INV])["files"]

    def run_court(self, extract=read_pdf_fast, **kw):
        kw = {"write": True, "workers": 4, **kw}
        return rt.recover_court(self.fs, 2024, "9_13", extract, self.problems, NAMES, **kw)

    def run_all(self, **kw):
        return rt.run(self.fs, [2024], None, read_pdf_fast, self.problems, NAMES,
                      write=True, **kw)

    def app(self):
        return {n for n in self.fs.files if n.startswith("app/") and "_inventory" not in n}

    def test_writes_document_and_inventory(self):
        self.set_inventory(OTHER)
        rel = self.add(1)
        stats = self.run_court()
        doc = json.loads(self.fs.files[f"{rt.APP_ROOT}/{rel}.json"])
        self.assertIn("High Court", doc["judgment_text"])
        self.assertEqual((doc["cnr"], doc["decision_date"], doc["court_name"], doc["title"]),
                         ("UPHC010000012024", "03-02-2024", "Allahabad High Court", ""))
        self.assertEqual(self.inventory(), [OTHER, rel.split("/", 1)[1] + ".json"])
        self.assertEqual((stats["recovered"], stats["left"]), (1, 0))

    def test_same_fields_as_the_scraper(self):
        ours = rt.build_doc("year=2024/court=9_13/bench=b/UPHC010000012024_1_2024-02-03.pdf",
                            "text", NAMES)
        theirs = _build_app_doc("UPHC010000012024_1_2024-02-03", 2024, "9_13", "b", "9~13",
                                "Allahabad High Court", "", "text", "2024-02-03")
        theirs["metadata"]["court"] = "Allahabad High Court"   # the portal card names it
        self.assertEqual(ours, theirs)

    def test_calcutta_cnr(self):
        doc = rt.build_doc("year=2025/court=19_16/bench=b/WBCHCA0000011976_1_2025-11-03.pdf",
                           "t", {})
        self.assertEqual(doc["cnr"], "WBCHCA0000011976")

    def test_trial_run_stores_nothing(self):
        self.set_inventory(OTHER)
        self.add(1)
        self.add(2, pdf())
        before = dict(self.fs.files)
        stats = self.run_court(write=False)
        self.assertEqual(self.fs.files, before)
        self.assertEqual(self.problems.permanent(2024, "9_13"), {})
        self.assertEqual((stats["recovered"], stats["needs_ocr"], stats["left"]), (1, 1, 2))

    def test_existing_document_is_untouched(self):
        rel = self.add(1)
        self.fs.files[f"{rt.APP_ROOT}/{rel}.json"] = b"original"
        self.run_court()
        self.assertEqual(self.fs.files[f"{rt.APP_ROOT}/{rel}.json"], b"original")

    def test_document_stored_after_the_listing_is_untouched(self):
        rel = self.add(1)

        def extract(data):
            self.fs.files[f"{rt.APP_ROOT}/{rel}.json"] = b"from the scraper"
            return read_pdf_fast(data)

        stats = self.run_court(extract)
        self.assertEqual(self.fs.files[f"{rt.APP_ROOT}/{rel}.json"], b"from the scraper")
        self.assertEqual(stats["left"], 0)

    def test_empty_document_of_an_interrupted_upload_is_replaced(self):
        rel = self.add(1)
        self.fs.files[f"{rt.APP_ROOT}/{rel}.json"] = b""
        self.run_court()
        self.assertTrue(self.fs.files[f"{rt.APP_ROOT}/{rel}.json"])

    def test_document_without_text_gets_text_and_keeps_its_details(self):
        rel = self.add(1)
        old = {"doc_id": "x", "title": "A v. B", "judge": "J", "full_text": "",
               "judgment_text": "  "}
        self.fs.files[f"{rt.APP_ROOT}/{rel}.json"] = json.dumps(old).encode()
        self.assertEqual(rt.show_status(self.fs, [2024], None, self.problems), 1)
        stats = self.run_court()
        doc = json.loads(self.fs.files[f"{rt.APP_ROOT}/{rel}.json"])
        self.assertEqual((doc["title"], doc["judge"], doc["doc_id"]), ("A v. B", "J", "x"))
        self.assertIn("High Court", doc["judgment_text"])
        self.assertEqual(doc["full_text"], doc["judgment_text"])
        self.assertEqual((stats["doc_without_text"], stats["recovered"], stats["left"]),
                         (1, 1, 0))
        self.assertEqual(rt.show_status(self.fs, [2024], None, self.problems), 0)

    def test_short_document_with_text_is_untouched(self):
        rel = self.add(1)
        stored = json.dumps({"judgment_text": "Short order. Dismissed."}).encode()
        self.fs.files[f"{rt.APP_ROOT}/{rel}.json"] = stored
        self.assertEqual(self.run_court()["missing"], 0)
        self.assertEqual(self.fs.files[f"{rt.APP_ROOT}/{rel}.json"], stored)

    def test_error_page_with_empty_document_is_reported_for_the_scraper(self):
        rel = self.add(1, b"<html>Error 404</html>")
        stored = json.dumps({"judgment_text": ""}).encode()
        self.fs.files[f"{rt.APP_ROOT}/{rel}.json"] = stored
        with self.assertLogs(rt.log, "ERROR") as logs:
            rt.log.setLevel("INFO")
            code = self.run_all()
        self.assertEqual(code, 0)          # nothing this tool can still do
        self.assertEqual(self.fs.files[f"{rt.APP_ROOT}/{rel}.json"], stored)
        self.assertEqual(self.problems.permanent(2024, "9_13"),
                         {rel + ".pdf": "error_page"})
        self.assertTrue(any("--rescan --sync-index" in line for line in logs.output))

    def test_unusable_pdfs_are_recorded_and_not_retried(self):
        self.add(1, pdf())
        self.add(2, pdf(GARBLED))
        self.add(3, b"<html>error</html>")
        stats = self.run_court()
        self.assertEqual(self.app(), set())
        self.assertEqual((stats["needs_ocr"], stats["garbled_text"], stats["error_page"]),
                         (1, 1, 1))
        again = self.run_court()
        self.assertEqual((again["known_problem"], again["needs_ocr"], again["left"]), (3, 0, 0))
        self.assertEqual(self.run_court(retry_problems=True)["needs_ocr"], 1)

    def test_storage_error_is_retried_next_run(self):
        self.set_inventory(OTHER)
        self.add(1)
        rel = self.add(2)
        self.fs.fail = lambda op, name: op == "write" and rel in name
        self.assertEqual(self.run_court()["left"], 1)
        self.assertEqual(len(self.inventory()), 2)
        self.fs.fail = lambda op, name: False
        self.assertEqual(self.run_court()["left"], 0)
        self.assertEqual(len(self.inventory()), 3)
        rows = self.problems._conn.execute("SELECT COUNT(*) FROM problems").fetchone()
        self.assertEqual(rows, (0,))

    def test_run_stops_when_storage_is_down(self):
        for n in range(30):
            self.add(n, court="33_10")
        self.add(40)
        self.fs.fail = lambda op, name: op == "read" and "court=33_10" in name
        with patch.object(rt, "MAX_FAIL_STREAK", 5):
            code = self.run_all()
        self.assertEqual((code, self.app()), (1, set()))   # 9_13 was not started either

    def test_stopped_run_continues(self):
        self.set_inventory(OTHER)
        for n in range(12):
            self.add(n)
        stop = threading.Event()

        def extract(data):
            stop.set()
            return read_pdf_fast(data)

        first = self.run_court(extract, workers=2, stop=stop)
        self.assertTrue(0 < first["recovered"] < 12)
        self.assertEqual(first["left"], 12 - first["recovered"])
        self.assertEqual(len(self.inventory()), 1 + first["recovered"])
        second = self.run_court()
        self.assertEqual(second["recovered"], 12 - first["recovered"])
        self.assertEqual(len(self.inventory()), 13)

    def test_documents_of_a_killed_run_reach_the_inventory(self):
        rel = self.add(1)
        self.fs.files[f"{rt.APP_ROOT}/{rel}.json"] = b"{}"
        self.set_inventory(OTHER)
        self.run_court()
        self.assertEqual(self.inventory(), [OTHER, rel.split("/", 1)[1] + ".json"])

    def test_inventory_stage_b_rebuilds_itself_is_left_alone(self):
        self.add(1)
        self.run_court()
        self.assertNotIn(INV, self.fs.files)   # one court's list would hide the others
        self.add(2)
        self.set_inventory("bare_name.json")
        self.run_court()
        self.assertEqual(self.inventory(), ["bare_name.json"])

    def test_unreadable_inventory_is_reported_and_kept(self):
        self.add(1)
        self.fs.files[INV] = b"{broken"
        self.assertEqual((self.run_all(), self.fs.files[INV]), (1, b"{broken"))

    def test_status_and_exit_code_over_all_courts(self):
        self.add(1)
        self.add(2, court="8_9")
        self.assertEqual(rt.show_status(self.fs, [2024], None, self.problems), 2)
        self.assertEqual(self.run_all(), 0)
        self.assertEqual(rt.show_status(self.fs, [2024], None, self.problems), 0)

    def test_limit_takes_from_every_bench(self):
        for n in range(10):
            self.add(n, bench="b1" if n < 5 else "b2")
        stats = self.run_court(limit=2)
        self.assertEqual((stats["recovered"], stats["left"]), (2, 8))
        self.assertEqual({n.split("bench=")[1][:2] for n in self.app()}, {"b1", "b2"})


class ExtractorTests(unittest.TestCase):
    def test_hanging_pdf_costs_one_document(self):
        slow = rt.Extractor(1, func=time.sleep, timeout=1)
        self.addCleanup(slow.close)
        self.assertEqual(slow(30), ("unreadable_pdf", ""))
        slow._timeout = 30
        self.assertIsNone(slow(0))   # the replacement worker answers

    def test_killed_run_leaves_no_workers(self):
        code = ("import os, sys, time\n"
                "from pipelines.scrape.hc import recover_text as rt\n"
                "def beat(path):\n"
                "    while True:\n"
                "        with open(path, 'a') as f: f.write('x')\n"
                "        time.sleep(0.1)\n"
                "if __name__ == '__main__':\n"
                "    pool = rt.Extractor._new()\n"
                "    pool.apply_async(beat, (sys.argv[1],))\n"
                "    print(os.getpid(), flush=True)\n"
                "    time.sleep(60)\n")
        with tempfile.TemporaryDirectory() as tmp:
            script, beats = Path(tmp) / "run.py", Path(tmp) / "beats"
            script.write_text(code)
            run = subprocess.Popen([sys.executable, str(script), str(beats)],
                                   stdout=subprocess.PIPE,
                                   env={**os.environ, "PYTHONPATH": os.getcwd()})
            pid = int(run.stdout.readline())
            deadline = time.time() + 30
            while not beats.exists() and time.time() < deadline:
                time.sleep(0.1)
            os.kill(pid, signal.SIGTERM)
            run.communicate()
            time.sleep(1.5)
            size = beats.stat().st_size
            time.sleep(1)
            self.assertEqual(beats.stat().st_size, size)

    def test_reads_pdf_in_worker(self):
        ex = rt.Extractor(1)
        self.addCleanup(ex.close)
        self.assertEqual(ex(pdf(ENGLISH))[0], "")


class GarbledTests(unittest.TestCase):
    def test_garbled(self):
        self.assertFalse(looks_garbled(ENGLISH))
        self.assertTrue(looks_garbled(GARBLED))
        self.assertFalse(looks_garbled("यह आदेश न्यायालय द्वारा पारित किया गया है " * 10))


if __name__ == "__main__":
    unittest.main()
