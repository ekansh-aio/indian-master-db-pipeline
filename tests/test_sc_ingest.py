"""SC ingest: storage, resume, de-duplication and failure handling. Offline:
fake storage, in-memory sources and temporary tracker DBs only.

  python -m unittest discover -s tests
"""

import json
import logging
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pipelines.process.sc as stage_b
from core.inventory import compute_deltas
from pipelines.scrape.hc import tracker
from pipelines.scrape.sc import ingest, run
from pipelines.scrape.sc.local_sources import AdlsPdfSource, FolderSource
from pipelines.scrape.sc.my_source import MySource
from pipelines.scrape.sc.source import (
    JudgmentSource, Record, SourceError, StopRun,
)
from test_resilience import FakeFS

PDF = ingest.PDF_ROOT
APP = ingest.APP_ROOT
JAN = (date(2026, 1, 1), date(2026, 1, 31))


def pdf(text="This is the text of a judgment of the court. " * 3):
    """A small complete PDF whose page holds `text` ("" for a scanned page)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1, xref)
    return bytes(out)


def key(n):
    return f"2026_1_{n}_{n + 9}_EN"


class Source(JudgmentSource):
    name = "test"
    min_interval = 0.0

    def __init__(self, files, records=None):
        self.files = files      # key -> bytes, or an exception to raise
        self.records = records
        self.fetched = []
        self.searches = []

    def search(self, from_date, to_date):
        self.searches.append((from_date, to_date))
        if self.records is not None:
            return iter(self.records)
        return iter([Record(key=k, year=2026, decision_date="2026-01-15")
                     for k in self.files])

    def fetch(self, record):
        self.fetched.append(record.key)
        body = self.files[record.key]
        if isinstance(body, Exception):
            raise body
        return body


class Case(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.conn = tracker.get_conn(Path(self.tmp.name) / "sc.db")
        self.addCleanup(self.conn.close)
        self.fs = FakeFS()
        self.uploads = []
        self.fail_uploads = ""
        patcher = patch.object(ingest, "UPLOAD_RETRIES", 1)
        patcher.start()
        self.addCleanup(patcher.stop)

    def upload(self, path, data):
        if self.fail_uploads and self.fail_uploads in path:
            return "storage said no"
        self.uploads.append(path)
        self.fs.files[path] = data
        return ""

    def job(self, source, **kw):
        return ingest.SCIngest(source, self.conn, self.fs, self.upload,
                               self.fs.files.get, **kw)

    def go(self, source, windows=(JAN,), **kw):
        job = self.job(source, **kw)
        return job.run(list(windows)), job.stats

    def app_path(self, n):
        return f"{APP}/2026/{key(n)}.json"

    def pdf_path(self, n):
        return f"{PDF}/year=2026/english/{key(n)}.pdf"

    def failures(self):
        return {r[0]: (r[1], r[2]) for r in self.conn.execute(
            "SELECT doc_key, reason, status FROM failures")}

    def inventory(self, root):
        return json.loads(self.fs.files[f"{root}/_inventory.json"])["files"]


class StoringTests(Case):
    def test_pdf_then_app_document_then_inventories(self):
        self.fs.files[f"{APP}/2026/_inventory.json"] = json.dumps(
            {"files": ["older.json"]}).encode()
        record = Record(key=key(1), year=2026, title="A v B", judge="J",
                        decision_date="2026-01-15",
                        extra={"citation": "x", "full_text": "not this"})
        clean, stats = self.go(Source({key(1): pdf()}, [record]))
        self.assertTrue(clean)
        self.assertEqual(stats["stored"], 1)
        self.assertEqual(self.uploads, [self.pdf_path(1), self.app_path(1)])
        doc = json.loads(self.fs.files[self.app_path(1)])
        self.assertEqual((doc["doc_id"], doc["year"], doc["title"], doc["judge"]),
                         (key(1), "2026", "A v B", "J"))
        self.assertEqual(doc["decision_date"], "15-01-2026")
        self.assertIn("text of a judgment", doc["full_text"])
        self.assertEqual(doc["metadata"], {"citation": "x"})
        self.assertNotIn("cnr", doc)
        self.assertEqual(self.inventory(f"{APP}/2026"),
                         sorted(["older.json", f"{key(1)}.json"]))
        self.assertEqual(self.inventory(f"{PDF}/year=2026"),
                         [f"year=2026/english/{key(1)}.pdf"])

    def test_a_second_run_fetches_and_uploads_nothing(self):
        files = {key(1): pdf()}
        self.go(Source(files))
        self.uploads.clear()
        source = Source(files)
        clean, stats = self.go(source, rescan=True)
        self.assertTrue(clean)
        self.assertEqual((stats["already_stored"], source.fetched, self.uploads),
                         (1, [], []))

    def test_existing_documents_are_never_overwritten(self):
        old = json.dumps({"doc_id": "ab" * 32}).encode()
        self.fs.files[f"{APP}/2026/{key(1).lower()}.json"] = old
        source = Source({key(1): pdf()})
        _, stats = self.go(source)
        self.assertEqual((stats["already_stored"], source.fetched, self.uploads),
                         (1, [], []))
        self.assertEqual(self.fs.files[f"{APP}/2026/{key(1).lower()}.json"], old)

    def test_a_stored_pdf_is_used_instead_of_fetching(self):
        self.fs.files[self.pdf_path(1)] = pdf()
        source = Source({key(1): SourceError("must not be asked")})
        _, stats = self.go(source)
        self.assertEqual((stats["stored_from_pdf"], source.fetched), (1, []))
        self.assertEqual(self.uploads, [self.app_path(1)])

    def test_a_broken_stored_pdf_is_fetched_again(self):
        self.fs.files[self.pdf_path(1)] = b"%PDF-1.4 cut"
        source = Source({key(1): pdf()})
        _, stats = self.go(source)
        self.assertEqual((stats["stored"], source.fetched), (1, [key(1)]))
        self.assertEqual(self.fs.files[self.pdf_path(1)], pdf())

    def test_regional_judgments_get_a_pdf_only(self):
        record = Record(key="x_HIN", year=2026, language="regional")
        files = {"x_HIN": pdf()}
        _, stats = self.go(Source(files, [record]))
        self.assertEqual(stats["stored_pdf_only"], 1)
        self.assertEqual(self.uploads, [f"{PDF}/year=2026/regional/x_HIN.pdf"])

    def test_a_dry_run_writes_nothing(self):
        source = Source({key(1): pdf()})
        _, stats = self.go(source, dry_run=True)
        self.assertEqual((stats["would_store"], source.fetched, self.fs.files),
                         (1, [], {}))
        self.assertEqual(tracker.all_progress(self.conn), [])

    def test_limit_stops_after_that_many(self):
        source = Source({key(n): pdf(f"judgment number {n} " * 5) for n in (1, 2, 3)})
        _, stats = self.go(source, limit=2)
        self.assertEqual((stats["stored"], len(source.fetched)), (2, 2))
        self.assertEqual(tracker.all_progress(self.conn), [])


class FailureTests(Case):
    def test_bad_downloads_retry_then_park(self):
        source = Source({key(1): b"<html>error</html>", key(2): pdf()[:60]})
        for attempt in (1, 2, 3):
            self.assertEqual(tracker.all_progress(self.conn), [])
            self.go(source, max_attempts=3)
        self.assertEqual(self.failures(), {
            f"2026/{key(1)}": ("bad_format", "dead"),
            f"2026/{key(2)}": ("truncated_pdf", "dead")})
        self.assertEqual(self.uploads, [])
        # parked failures no longer hold the window open, and are left alone
        self.assertEqual(tracker.all_progress(self.conn)[0][2], "2026-01-31")
        source.fetched.clear()
        _, stats = self.go(source, rescan=True)
        self.assertEqual((stats["parked"], source.fetched), (2, []))

    def test_success_clears_the_failure(self):
        files = {key(1): SourceError("later")}
        clean, _ = self.go(Source(files))
        self.assertFalse(clean)
        files[key(1)] = pdf()
        clean, _ = self.go(Source(files))
        self.assertTrue(clean)
        self.assertEqual(self.failures(), {})

    def test_a_permanent_error_is_not_tried_again(self):
        source = Source({key(1): SourceError("gone", permanent=True)})
        self.go(source)
        self.go(source, rescan=True)
        self.assertEqual(source.fetched, [key(1)])

    def test_a_pdf_without_text_is_kept_but_not_processed(self):
        self.go(Source({key(1): pdf("")}))
        self.assertEqual(self.uploads, [self.pdf_path(1)])
        self.assertEqual(self.failures(),
                         {f"2026/{key(1)}": ("needs_ocr", "dead")})

    def test_the_same_pdf_under_another_name_is_stored_once(self):
        self.go(Source({key(1): pdf(), key(2): pdf()}))
        self.assertEqual(self.uploads, [self.pdf_path(1), self.app_path(1)])
        self.assertEqual(self.failures(),
                         {f"2026/{key(2)}": ("duplicate_pdf", "dead")})

    def test_a_failed_app_upload_is_finished_from_the_stored_pdf(self):
        self.fail_uploads = APP
        clean, _ = self.go(Source({key(1): pdf()}))
        self.assertFalse(clean)
        self.fail_uploads = ""
        source = Source({key(1): SourceError("must not be asked")})
        clean, stats = self.go(source)
        self.assertEqual((clean, stats["stored_from_pdf"], source.fetched),
                         (True, 1, []))

    def test_storage_that_keeps_failing_ends_the_run(self):
        self.fail_uploads = "/"
        source = Source({key(n): pdf(f"judgment number {n} " * 5) for n in range(1, 10)})
        with self.assertRaises(ingest.StorageUnavailable):
            self.go(source)
        self.assertEqual(len(source.fetched), ingest.MAX_UPLOAD_STREAK)

    def test_nothing_is_fetched_when_storage_cannot_be_listed(self):
        self.fs.broken = True
        source = Source({key(1): pdf()})
        with self.assertRaises(ingest.StorageUnavailable):
            self.go(source)
        self.assertEqual(source.fetched, [])

    def test_downloads_that_keep_failing_end_the_run(self):
        source = Source({key(n): SourceError("down") for n in range(1, 10)})
        with self.assertRaises(StopRun):
            self.go(source)
        self.assertEqual(len(source.fetched), 5)

    def test_searches_that_keep_failing_end_the_run(self):
        class Down(Source):
            def search(self, a, b):
                raise SourceError("down")
        windows = [(date(2026, m, 1), date(2026, m, 28)) for m in range(1, 6)]
        with self.assertRaises(StopRun):
            self.go(Down({}), windows)
        self.assertEqual(tracker.all_progress(self.conn), [])

    def test_bad_records_are_reported_and_do_not_stop_the_run(self):
        records = [Record(key="../etc", year=2026), Record(key="a.pdf", year=2026),
                   Record(key="a", year=0), "nonsense",
                   Record(key=key(1), year=2026)]
        clean, stats = self.go(Source({key(1): pdf()}, records))
        self.assertEqual((clean, stats["bad_records"], stats["stored"]), (False, 4, 1))

    def test_an_unimplemented_source_records_no_failure(self):
        class Unfilled(JudgmentSource):
            def search(self, from_date, to_date):
                raise NotImplementedError("unfilled")

        with self.assertRaises(NotImplementedError):
            self.go(Unfilled())
        self.assertEqual((self.failures(), self.uploads), ({}, []))


class WindowTests(Case):
    def test_a_finished_window_is_not_searched_again(self):
        self.go(Source({key(1): pdf()}))
        source = Source({key(1): pdf()})
        _, stats = self.go(source)
        self.assertEqual((stats["windows_skipped"], source.searches), (1, []))

    def test_an_empty_answer_is_searched_again(self):
        source = Source({})
        self.go(source)
        self.go(source)
        self.assertEqual(len(source.searches), 2)

    def test_windows_are_months_and_resume_from_the_cursor(self):
        args = run.parse_args(["--source", "mine", "--start-date", "2026-01-15",
                               "--end-date", "2026-03-02"])
        self.assertEqual(run.build_windows(args, MySource(), self.conn), [
            (date(2026, 1, 15), date(2026, 1, 31)),
            (date(2026, 2, 1), date(2026, 2, 28)),
            (date(2026, 3, 1), date(2026, 3, 2))])
        args = run.parse_args(["--source", "mine"])
        with self.assertRaises(ValueError):
            run.build_windows(args, MySource(), self.conn)
        tracker.mark_window_done(self.conn, "SC", "2026-01-01", "2026-03-31")
        windows = run.build_windows(args, MySource(), self.conn, date(2026, 4, 5))
        self.assertEqual((windows[0][0], windows[-1][1]),
                         (date(2026, 3, 1), date(2026, 4, 5)))


class RetryAndDuplicateTests(Case):
    def test_retry_dead_reopens_a_finished_window(self):
        files = {key(1): pdf(), key(2): SourceError("gone", permanent=True)}
        self.go(Source(files))
        source = Source({key(1): pdf(), key(2): pdf("another judgment text " * 5)})
        self.go(source)
        self.assertEqual(source.searches, [])          # finished: skipped
        tracker.requeue_dead(self.conn, "SC")
        _, stats = self.go(source)
        self.assertEqual((stats["stored"], self.failures()), (1, {}))

    def test_an_auto_run_includes_older_months_with_a_retry(self):
        tracker.mark_window_done(self.conn, "SC", "2026-01-01", "2026-03-31")
        tracker.record_failure(self.conn, "2026/x", "SC", "", "2026-01-15", "e", "", "",
                               False, 3)
        windows = run.build_windows(run.parse_args(["--source", "mine"]), MySource(),
                                    self.conn, date(2026, 4, 5))
        self.assertEqual(windows[:2], [JAN, (date(2026, 3, 1), date(2026, 3, 31))])

    def test_a_failure_is_dated_inside_the_window_that_listed_it(self):
        self.go(Source({"x": SourceError("down")},
                       [Record(key="x", year=2026, decision_date="2025-12-01")]))
        self.assertEqual(self.conn.execute(
            "SELECT decision_date FROM failures").fetchone()[0], "2026-01-01")

    def test_a_failure_no_longer_listed_is_parked_in_the_end(self):
        tracker.record_failure(self.conn, "2026/x", "SC", "", "2026-01-15", "e", "", "",
                               False, 3)
        for _ in range(2):
            self.go(Source({key(1): pdf()}))
        self.assertEqual(self.failures(), {"2026/x": ("not_returned", "dead")})

    def test_a_future_end_date_or_cursor_is_capped(self):
        today = date(2026, 4, 5)
        args = run.parse_args(["--source", "mine", "--start-date", "2026-03-01",
                               "--end-date", "2027-01-01"])
        self.assertEqual(run.build_windows(args, MySource(), self.conn, today)[-1][1],
                         today)
        tracker.mark_window_done(self.conn, "SC", "2026-01-01", "2026-03-31")
        with self.conn:
            self.conn.execute("UPDATE scrape_progress SET scraped_through='2099-12-31'")
        windows = run.build_windows(run.parse_args(["--source", "mine"]), MySource(),
                                    self.conn, today)
        self.assertEqual(windows[0][0], date(2026, 3, 6))

    def test_a_parked_regional_copy_does_not_block_the_english_one(self):
        regional = Record(key="x", year=2026, language="regional")
        self.go(Source({"x": SourceError("gone", permanent=True)}, [regional]))
        _, stats = self.go(Source({"x": pdf()}, [Record(key="x", year=2026)]),
                           rescan=True)
        self.assertEqual((stats["stored"], self.failures()),
                         (1, {"2026/x/regional": ("fetch_error", "dead")}))

    def same_pdf(self, *cnrs):
        records = [Record(key=key(n), year=2026, cnr=c) for n, c in enumerate(cnrs, 1)]
        return Source({r.key: pdf() for r in records}, records)

    def test_connected_cases_with_the_same_pdf_are_both_stored(self):
        _, stats = self.go(self.same_pdf("CNR1", "CNR2"))
        self.assertEqual((stats["stored"], self.failures()), (2, {}))

    def test_the_same_pdf_with_the_same_cnr_is_a_duplicate(self):
        self.go(self.same_pdf("CNR1", "cnr1"))
        self.assertEqual(self.failures(),
                         {f"2026/{key(2)}": ("duplicate_pdf", "dead")})

    def test_a_deleted_file_does_not_block_the_same_pdf_under_any_name(self):
        for n in (2, 1):
            self.go(Source({key(1): pdf()}), rescan=True)
            self.fs.files.clear()
            _, stats = self.go(Source({key(n): pdf()}), rescan=True)
            self.assertEqual((stats["stored"], self.failures()), (1, {}))
            self.fs.files.clear()

    def test_the_old_duplicate_table_is_imported(self):
        self.conn.execute("CREATE TABLE sc_content(sha256 TEXT PRIMARY KEY, path TEXT)")
        self.conn.execute("INSERT INTO sc_content VALUES ('h','year=2026/english/a.pdf')")
        for _ in range(2):
            self.job(Source({}))
        self.assertEqual([tuple(r) for r in self.conn.execute("SELECT * FROM sc_pdfs")],
                         [("h", "year=2026/english/a.pdf", "")])


class StoredNameTests(Case):
    NAME = "2026_2_217_241"

    def test_a_portal_name_matches_the_stored_english_file(self):
        self.fs.files[f"{APP}/2026/{self.NAME}_EN.json"] = b"{}"
        source = Source({self.NAME: pdf()})
        _, stats = self.go(source)
        self.assertEqual((stats["already_stored"], source.fetched, self.uploads),
                         (1, [], []))

    def test_a_new_one_is_fetched_by_its_portal_name_and_stored_with_en(self):
        source = Source({self.NAME: pdf()})
        _, stats = self.go(source)
        self.assertEqual(source.fetched, [self.NAME])
        self.assertEqual(self.uploads, [f"{PDF}/year=2026/english/{self.NAME}_EN.pdf",
                                        f"{APP}/2026/{self.NAME}_EN.json"])
        self.assertEqual(json.loads(self.fs.files[self.uploads[1]])["doc_id"],
                         f"{self.NAME}_EN")

    def test_a_stored_pdf_is_built_from_under_the_portal_name(self):
        self.fs.files[f"{PDF}/year=2026/english/{self.NAME}_EN.pdf"] = pdf()
        source = Source({self.NAME: pdf()})
        _, stats = self.go(source)
        self.assertEqual((stats["stored_from_pdf"], source.fetched), (1, []))

    def test_the_year_in_the_name_decides_the_folder(self):
        record = Record(key=self.NAME, year=2025, decision_date="2025-12-30")
        self.fs.files[f"{APP}/2026/{self.NAME}_EN.json"] = b"{}"
        _, stats = self.go(Source({}, [record]))
        self.assertEqual(stats["already_stored"], 1)

    def test_a_file_already_under_the_other_year_is_left_there(self):
        record = Record(key=self.NAME, year=2025, decision_date="2025-12-30")
        self.fs.files[f"{APP}/2025/{self.NAME}_EN.json"] = b"{}"
        _, stats = self.go(Source({}, [record]))
        self.assertEqual(stats["already_stored"], 1)

    def test_other_names_and_regional_copies_keep_their_name(self):
        records = [Record(key="my_file", year=2026),
                   Record(key=f"{self.NAME}_HIN", year=2026, language="regional")]
        self.go(Source({r.key: pdf(r.key * 20) for r in records}, records))
        self.assertIn(f"{APP}/2026/my_file.json", self.uploads)
        self.assertIn(f"{PDF}/year=2026/regional/{self.NAME}_HIN.pdf", self.uploads)

    def test_english_only_skips_regional_copies(self):
        records = [Record(key=self.NAME, year=2026),
                   Record(key=f"{self.NAME}_HIN", year=2026, language="regional")]
        source = Source({r.key: pdf(r.key * 20) for r in records}, records)
        clean, stats = self.go(source, english_only=True)
        self.assertEqual(source.fetched, [self.NAME])
        self.assertEqual((clean, stats["stored"], stats["regional_skipped"]),
                         (True, 1, 1))


class MineBatchTests(Case):
    def test_fetches_are_batched_and_processed_during_cooldown(self):
        class MineSource(Source):
            name = "mine"

        source = MineSource({key(1): pdf("first judgment " * 5),
                             key(2): pdf("second judgment " * 5)})
        calls = []

        def fake_run(args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(returncode=0)

        with patch.object(ingest, "BATCH_SIZE", 2), \
             patch.object(ingest, "BATCH_COOLDOWN", 0), \
             patch.object(ingest.PACER, "hold") as hold, \
             patch.object(ingest.subprocess, "run", fake_run):
            clean, stats = self.go(source)

        self.assertTrue(clean)
        self.assertEqual((stats["batched"], stats["stored"]), (2, 2))
        self.assertEqual(source.fetched, [key(1), key(2)])
        hold.assert_called_once_with(0, "SC fetch batch cooldown")
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertIn("--no-gpu", args)
        self.assertEqual(kwargs["env"]["SC_CHUNK_KEYS"],
                         f"{key(1)}.json,{key(2)}.json")
        self.assertEqual(stats["chunk_batches"], 1)


class LocalSourceTests(Case):
    def test_folder_with_and_without_metadata(self):
        folder = Path(self.tmp.name) / "in"
        (folder / "sub").mkdir(parents=True)
        (folder / f"{key(1)}.pdf").write_bytes(pdf("first judgment " * 5))
        (folder / "sub" / "A v B.pdf").write_bytes(pdf("second judgment " * 5))
        (folder / "sub" / "A v B.json").write_text(
            json.dumps({"decision_date": "2025-03-04", "title": "A v B"}))
        (folder / "unknown.pdf").write_bytes(pdf("third judgment " * 5))
        source = FolderSource(folder)
        _, stats = self.go(source, [(date(1950, 1, 1), date(2026, 12, 31))])
        self.assertEqual((stats["stored"], stats["bad_records"]), (2, 1))
        self.assertIn(self.app_path(1), self.fs.files)
        self.assertIn(f"{APP}/2025/A_v_B.json", self.fs.files)
        self.assertEqual(tracker.all_progress(self.conn), [])

    def test_stored_pdfs_without_a_document_get_one(self):
        self.fs.files[self.pdf_path(1)] = pdf("first judgment " * 5)
        self.fs.files[self.pdf_path(2)] = pdf("second judgment " * 5)
        self.fs.files[self.app_path(2)] = b"{}"
        source = AdlsPdfSource(self.fs, PDF)
        _, stats = self.go(source, [JAN])
        self.assertEqual((stats["stored_from_pdf"], stats["already_stored"]), (1, 1))
        self.assertEqual(self.uploads, [self.app_path(1)])


class StageBUploadTests(unittest.TestCase):
    """Uploaded files are recorded by name too, so they are not re-checked."""

    def test_delta_empties_for_old_hash_ids_and_new_ones(self):
        paths = {
            f"p/2024/{name}_all_chunks.json": doc_id
            for name, doc_id in (("held", "ab" * 32), ("new", "new"),
                                 ("refused", "cd" * 32))}
        pipeline = object.__new__(stage_b.JudgmentPipeline)
        pipeline.no_resume, pipeline.es_index, pipeline.top_k = False, "i", 12
        pipeline._read_batch_parallel = lambda batch: [
            (p, [{"doc_id": paths[p], "text": "t"}]) for p in batch]
        new_ids = set()
        stats = {"es_errors": 0, "es_uploaded": 0, "skipped_es": 0}
        with patch.object(stage_b, "bulk_mget_exists", return_value={"ab" * 32}), \
             patch.object(stage_b, "weighted_topk_selection", return_value=[0]), \
             patch.object(stage_b, "embed_texts",
                          return_value=[SimpleNamespace(tolist=lambda: [0.0])] * 2), \
             patch.object(stage_b, "bulk_upload_with_retry",
                          return_value=(1, 1, {"cd" * 32})):
            pipeline._flush_es_batch(
                list(paths), None, None, None,
                SimpleNamespace(mark_batch_done=lambda ids: None), stats, new_ids)
        processed = {p.split("/", 1)[1] for p in paths}
        _, pending = compute_deltas(set(), processed, new_ids, "sc", 2024)
        self.assertEqual(pending, {"2024/refused_all_chunks.json"})


if __name__ == "__main__":
    unittest.main()
