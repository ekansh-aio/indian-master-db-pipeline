"""Pacing, resume, de-duplication and failure handling. Offline: no portal,
storage or search cluster is contacted, and only temporary tracker DBs are used.

  python -m unittest discover -s tests
"""

import io
import json
import logging
import tempfile
import threading
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests
from azure.core.exceptions import ResourceNotFoundError
from elasticsearch import AuthorizationException
from pypdf import PdfWriter

import core.elasticsearch_client as esc
import pipelines.process.hc as hc
from core.inventory import merge_inventory_fs
from pipelines.scrape.hc import downloader, pacer, tracker
from pipelines.scrape.hc import run as hc_run
from pipelines.scrape.hc.storage_index import Dataset, StorageIndex

APP = "app/High_Court_Judgements"
PDF = "pdf/High_Court_Judgements"


class FakeFS:
    """The few FileSystemClient calls the pipeline makes, kept in a dict."""

    def __init__(self, files=None, broken=False):
        self.files = dict(files or {})
        self.broken = broken

    def get_file_client(self, path):
        def download():
            if self.broken:
                raise OSError("storage is down")
            if path not in self.files:
                raise ResourceNotFoundError("missing")
            return SimpleNamespace(readall=lambda: self.files[path])

        def upload(data, overwrite=True):
            if self.broken:
                raise OSError("storage is down")
            self.files[path] = data

        return SimpleNamespace(download_file=download, upload_data=upload)

    def get_paths(self, path, recursive=True):
        if self.broken:
            raise OSError("storage is down")
        return [SimpleNamespace(name=n, is_directory=False, content_length=len(d))
                for n, d in sorted(self.files.items()) if n.startswith(path + "/")]


def inventory(*files):
    return json.dumps({"files": list(files)}).encode()


# ── pacing ─────────────────────────────────────────────────────────────────────

class FakeClock:
    """Time that only moves when someone waits."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def is_set(self):
        return False

    def wait(self, seconds):
        self.now += seconds
        return False


def answer(status, headers=None):
    return lambda: SimpleNamespace(status_code=status, headers=headers or {})


class PacerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.pacer = pacer.Pacer(2.0, self.clock, clock=self.clock)

    def sent_at(self, fn):
        times = []

        def call():
            times.append(self.clock.now)
            return fn()

        self.pacer.send(call)
        return times[0]

    def test_requests_are_spaced_to_the_ceiling_with_jitter(self):
        times = [self.sent_at(answer(200)) for _ in range(5)]
        for earlier, later in zip(times, times[1:]):
            gap = later - earlier
            self.assertGreaterEqual(gap, 0.5)
            self.assertLessEqual(gap, 0.6)

    def test_a_break_does_not_hide_a_refusal_already_in_flight(self):
        p = pacer.Pacer(10.0, self.clock, clock=self.clock, jitter=0,
                        break_every=1, break_seconds=5)

        def refused():
            # Another worker finishes, and starts a break, while this one waits.
            self.clock.wait(1.0)
            p._break()
            return SimpleNamespace(status_code=403, headers={})

        p.send(refused)
        self.assertEqual(p._refusals, 1)

    def test_a_short_break_follows_every_n_requests(self):
        p = pacer.Pacer(10.0, self.clock, clock=self.clock,
                        jitter=0.0, break_every=3, break_seconds=2)
        times = []
        for _ in range(4):
            p.send(lambda: (times.append(self.clock.now), answer(200)())[1])
        self.assertGreaterEqual(times[3] - times[2], 2.0)

    def test_overload_halves_the_rate_and_honours_retry_after(self):
        first = self.sent_at(answer(429, {"Retry-After": "30"}))
        self.assertEqual(self.pacer.rate, 1.0)
        self.assertGreaterEqual(self.sent_at(answer(200)) - first, 30)

    def test_rate_recovers_but_never_passes_the_ceiling(self):
        self.pacer.send(answer(503))
        for _ in range(200):
            self.pacer.send(answer(200))
        self.assertEqual(self.pacer.rate, 2.0)

    def test_a_portal_that_stays_down_aborts_the_run(self):
        def down():
            raise requests.ConnectionError("down")

        start = self.clock.now
        with self.assertRaises(pacer.PortalAbort):
            for _ in range(100):
                try:
                    self.pacer.send(down)
                except requests.ConnectionError:
                    pass
        self.assertGreater(self.clock.now - start, pacer.BREAKER_PAUSE)

    def test_repeated_refusals_abort_the_run(self):
        sent = 0
        with self.assertRaises(pacer.PortalAbort):
            for _ in range(10):
                self.pacer.send(answer(403))
                sent += 1
        self.assertEqual(sent, pacer.REFUSAL_LIMIT)


# ── tracker DB ─────────────────────────────────────────────────────────────────

class TempDB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.conn = self.open("pdf.db")
        self.app_conn = self.open("app.db")

    def open(self, name):
        conn = tracker.get_conn(self.dir / name)
        self.addCleanup(conn.close)
        return conn


class TrackerTests(TempDB):
    def test_cursor_does_not_jump_over_a_gap(self):
        tracker.mark_window_done(self.conn, "1~1", "2024-01-01", "2024-01-31")
        tracker.mark_window_done(self.conn, "1~1", "2024-03-01", "2024-03-31")
        self.assertEqual(tracker.all_progress(self.conn)[0][2], "2024-01-31")
        tracker.mark_window_done(self.conn, "1~1", "2024-02-01", "2024-02-29")
        self.assertEqual(tracker.all_progress(self.conn)[0][2], "2024-02-29")

    def test_a_window_walked_too_early_is_walked_again(self):
        tracker.mark_window_done(self.conn, "1~1", "2024-01-01", "2024-01-31",
                                 completed_on="2024-02-02")
        self.assertFalse(tracker.window_settled(
            self.conn, "1~1", "2024-01-01", "2024-01-31", 14))
        tracker.mark_window_done(self.conn, "1~1", "2024-01-01", "2024-01-31",
                                 completed_on="2024-03-01")
        self.assertTrue(tracker.window_settled(
            self.conn, "1~1", "2024-01-01", "2024-01-31", 14))

    def test_failures_are_retried_then_parked_and_can_be_requeued(self):
        def fail():
            return tracker.record_failure(
                self.conn, "1_1/a", "1~1", "b", "2024-01-05", "download_fail",
                "x", "<html>", False, 3)

        self.assertEqual([fail()[1] for _ in range(3)], ["retry", "retry", "dead"])
        self.assertEqual(tracker.requeue_dead(self.conn), 1)
        self.assertEqual(len(tracker.pending_failures(self.conn, "1~1")), 1)

    def test_only_one_run_per_database(self):
        held = tracker.acquire_run_lock(self.dir / "pdf.db")
        with self.assertRaises(RuntimeError):
            tracker.acquire_run_lock(self.dir / "pdf.db")
        held.close()
        tracker.acquire_run_lock(self.dir / "pdf.db").close()


# ── history in storage ─────────────────────────────────────────────────────────

class StorageIndexTests(TempDB):
    def index(self):
        return StorageIndex([Dataset(self.app_conn, "app", APP, ".json", "hc", True)])

    def known(self, stem):
        return tracker.find_doc(self.app_conn, "app", f"1_1/{stem}")

    def test_existing_files_are_imported_from_the_inventory(self):
        fs = FakeFS({f"{APP}/year=2024/_inventory.json":
                     inventory("court=1_1/bench=b/A.json")})
        self.index().ensure_synced(fs, 2024)
        self.assertEqual(self.known("A"), "year=2024/court=1_1/bench=b/A.json")

    def test_bare_name_inventory_falls_back_to_listing(self):
        fs = FakeFS({
            f"{APP}/year=2024/_inventory.json": inventory("A.json"),
            f"{APP}/year=2024/court=1_1/bench=b/A.json": b"{}",
            f"{APP}/year=2024/court=1_1/bench=b/empty.json": b"",
        })
        self.index().ensure_synced(fs, 2024)
        self.assertIsNotNone(self.known("A"))
        self.assertIsNone(self.known("empty"))   # interrupted upload

    def test_unreadable_storage_is_not_treated_as_empty(self):
        with self.assertRaises(OSError):
            self.index().ensure_synced(FakeFS(broken=True), 2024)
        self.assertFalse(tracker.is_synced(self.app_conn, "app", 2024))

    def test_new_files_are_merged_into_the_inventory(self):
        path = f"{APP}/year=2024/_inventory.json"
        fs = FakeFS({path: inventory("court=1_1/bench=b/A.json", "B.json")})
        tracker.file_insert(self.app_conn, "year=2024/court=1_1/bench=b/B.json",
                            "app", 2, "now")
        self.assertEqual(self.index().flush_inventories(fs), 0)
        self.assertEqual(json.loads(fs.files[path])["files"],
                         ["court=1_1/bench=b/A.json", "court=1_1/bench=b/B.json"])

    def test_a_failed_inventory_write_stays_queued(self):
        tracker.file_insert(self.app_conn, "year=2024/court=1_1/bench=b/B.json",
                            "app", 2, "now")
        self.assertEqual(self.index().flush_inventories(FakeFS(broken=True)), 1)
        fs = FakeFS()
        self.assertEqual(self.index().flush_inventories(fs), 0)
        self.assertTrue(fs.files)

    def test_unreadable_inventory_is_never_overwritten(self):
        path = f"{APP}/year=2024/_inventory.json"
        fs = FakeFS({path: b"not json"})
        merged = merge_inventory_fs(fs, path, {"x/y.json"}, "hc", 2024, APP)
        self.assertEqual((merged, fs.files[path]), (0, b"not json"))


# ── scraper ────────────────────────────────────────────────────────────────────

def blank_pdf():
    out = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(out)
    return out.getvalue()


def card(stem, bench="hcbench"):
    return [1, f"<button onclick=\"javascript:open_pdf('0','','cnrorders/{bench}"
               f"/orders/{stem}.pdf#page=1')\">A v B</button>"]


class ScraperTests(TempDB):
    def scraper(self, **kw):
        args = dict(court_code="1~1", court_name="Test HC", conn=self.conn,
                    app_conn=self.app_conn, uploader=lambda path, data: "",
                    adls_prefix=PDF, app_prefix=APP,
                    captcha_model_path=Path("unused"))
        args.update(kw)
        s = downloader.CourtScraper(**args)
        s.session = MagicMock()
        s._ready = True
        return s

    def test_stored_pdf_is_reused_and_complete_docs_are_skipped(self):
        stem = "ABCD010000012024_1_2024-01-05"
        rel = f"year=2024/court=1_1/bench=hcbench/{stem}.pdf"
        tracker.file_insert(self.conn, rel, "HC_Scraped", 1, "now")
        uploads = []
        s = self.scraper(reader=lambda path: blank_pdf(),
                         uploader=lambda p, d: uploads.append(p) or "")
        s._download_pdf = MagicMock(side_effect=AssertionError("asked the portal"))
        with patch.object(downloader, "_inspect_pdf", return_value=("", "text " * 20)):
            self.assertEqual(s._process(s._identify(card(stem), "2024-01-31"), 0),
                             "backfilled")
        self.assertEqual(uploads, [f"{APP}/{rel[:-4]}.json"])
        self.assertEqual(s._process(s._identify(card(stem), "2024-01-31"), 0),
                         "skipped")

    def test_bad_downloads_are_recorded_and_never_stored(self):
        uploads = []
        s = self.scraper(uploader=lambda p, d: uploads.append(p) or "")
        for stem, body in (("A_2024-01-05", b"<html>error</html>"),
                           ("B_2024-01-05", b"%PDF-1.7 cut off")):
            s._download_pdf = MagicMock(return_value=body)
            self.assertTrue(s._handle(s._identify(card(stem), "2024-01-31"), 0))
        self.assertEqual(uploads, [])
        self.assertEqual({f["reason"] for f in
                          tracker.pending_failures(self.conn, "1~1")},
                         {"bad_format", "truncated_pdf"})

    def test_an_unparseable_result_does_not_stop_the_walk(self):
        s = self.scraper()
        s._search = MagicMock(side_effect=[[[1, "<div>nothing here</div>"]], []])
        self.assertTrue(s.walk("2024-01-01", "2024-01-31"))
        self.assertEqual(s.stats["parse_fail"], 1)

    def test_failing_storage_stops_the_court(self):
        s = self.scraper(uploader=lambda p, d: "storage down")
        s._download_pdf = MagicMock(return_value=blank_pdf())
        rows = [card(f"{i}_2024-01-05") for i in range(20)]
        s._search = MagicMock(side_effect=[rows, []])
        with patch.object(downloader, "UPLOAD_RETRIES", 1):
            with self.assertRaises(downloader.StorageUnavailable):
                s.walk("2024-01-01", "2024-01-31")
        self.assertEqual(s._download_pdf.call_count, downloader.MAX_UPLOAD_STREAK)

    def test_an_answer_without_a_result_list_is_not_an_empty_month(self):
        s = self.scraper(stop_event=FakeClock())
        s.session.request_api.return_value = SimpleNamespace(
            status_code=200, json=lambda: {"errormsg": "invalid token"})
        with self.assertRaises(downloader.SearchError):
            s.walk("2024-01-01", "2024-01-31")


# ── Stage B ────────────────────────────────────────────────────────────────────

class FakeChunker:
    def _split_sentences(self, text):
        return [text]

    def encode_batch(self, sentences):
        if any("poison" in s for s in sentences):
            raise ValueError("cannot encode")
        return [[0.0]] * len(sentences)

    def assemble_chunks_cpu(self, text, sentences, embeddings):
        return [{"text": text}], [text]

    def score_chunks(self, docs):
        return [[0.5] * len(chunks) for _, chunks in docs]


def stage_b():
    p = hc.JudgmentPipeline.__new__(hc.JudgmentPipeline)
    p.collection, p.es_index = "hc", "test_index"
    p.gpu, p.no_resume = False, False
    p.doc_type_config, p.schema_path, p.top_k = {"name": "test"}, "unused", 3
    p.stage = "all"
    p.fetcher, p.uploader = MagicMock(), MagicMock()
    p.semantic_chunker, p.role_classifier = FakeChunker(), None
    return p


class ChunkStageTests(unittest.TestCase):
    ROOT = f"{APP}/year=2024"

    def run_chunks(self, p, names):
        result = {}
        worker = threading.Thread(daemon=True, target=lambda: result.update(
            p._run_chunk_pipeline(
                2024, {f"court=1_1/bench=b/{n}.json" for n in names}, self.ROOT,
                "processed/x/year=2024", set(), "processed/x/year=2024/_inventory.json")))
        worker.start()
        worker.join(60)
        self.assertFalse(worker.is_alive(), "chunk pipeline hung")
        return result

    def test_bad_documents_do_not_take_the_others_with_them(self):
        p = stage_b()
        names = ["good1", "broken", "poison", "good2"]
        p.fetcher.list_files_iter.return_value = [
            f"{self.ROOT}/court=1_1/bench=b/{n}.json" for n in names]

        def read(path):
            stem = Path(path).stem
            if stem == "broken":
                raise ValueError("invalid JSON")
            return {"doc_id": stem, "judgment_text": f"{stem} text"}

        p.fetcher.read_json_file.side_effect = read
        p.uploader.upload_json_file.return_value = True
        result = self.run_chunks(p, names)
        self.assertEqual(result["adls_uploaded"], 2)
        self.assertEqual(result["chunk_errors"], 2)
        self.assertEqual({Path(r).name for r in result["processed_relpaths"]},
                         {"good1_all_chunks.json", "good2_all_chunks.json"})

    def test_a_dead_stage_does_not_hang_the_pipeline(self):
        p = stage_b()
        p.fetcher.list_files_iter.side_effect = OSError("listing failed")
        self.assertEqual(self.run_chunks(p, ["a"])["chunk_errors"], 1)


class SearchStageTests(unittest.TestCase):
    def run_es(self, flush, docs):
        p = stage_b()
        root = "processed/x/year=2024"
        p.fetcher.list_files_iter.return_value = [
            f"{root}/{i}_all_chunks.json" for i in range(docs)]
        p._flush_es_batch = flush
        saved = []
        with patch.object(hc, "build_es_client"), patch.object(hc, "ensure_index"), \
                patch.object(hc, "load_embedding_model"), \
                patch.object(hc, "ProgressTracker"), \
                patch.object(hc, "upload_inventory_es",
                             lambda f, c, y, ids: saved.append(set(ids))), \
                patch.dict("os.environ", {"PIPELINE_BUFFER_SIZE": "1"}):
            try:
                stats = p._run_es_pipeline(
                    2024, {f"{i}_all_chunks.json" for i in range(docs)},
                    root, "unused", set())
            except RuntimeError as e:
                stats = e
        return stats, saved

    def test_one_failed_batch_does_not_stop_the_upload(self):
        def flush(batch, es, model, pool, tracker_, stats, done):
            if "/1_" in batch[0]:
                raise ConnectionError("blip")
            done.add(batch[0])

        stats, saved = self.run_es(flush, 4)
        self.assertEqual(stats["es_errors"], 1)
        self.assertEqual(len(saved[-1]), 3)

    def test_a_dead_cluster_stops_the_year_but_keeps_progress(self):
        def flush(batch, es, model, pool, tracker_, stats, done):
            if "/0_" not in batch[0]:
                raise ConnectionError("down")
            done.add("0")

        error, saved = self.run_es(flush, 10)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(saved[-1], {"0"})

    def test_documents_already_indexed_are_recorded_as_done(self):
        p = stage_b()
        p._read_batch_parallel = lambda paths: [("p/A_all_chunks.json", [{"doc_id": "A"}])]
        done, stats = set(), {"es_uploaded": 0, "es_errors": 0, "skipped_es": 0}
        with patch.object(hc, "bulk_mget_exists", return_value={"A"}):
            p._flush_es_batch(["p/A_all_chunks.json"], None, None, None, None, stats, done)
        self.assertEqual(done, {"A"})

    def test_bare_name_app_inventory_is_rebuilt_from_storage(self):
        p = stage_b()
        p.stage = "embed"
        p.fetcher.read_json_file.side_effect = lambda path: {"files": ["A.json"]}
        p._scan_app_files = MagicMock(return_value={"court=1_1/bench=b/A.json"})
        p._scan_processed_files = MagicMock(return_value=set())
        p._run_es_pipeline = MagicMock(return_value={})
        p.process_year(2024)
        p._scan_app_files.assert_called_once()

    def test_a_failed_year_is_reported_and_the_next_still_runs(self):
        p = stage_b()
        p.stage = "embed"
        p._resolve_years = lambda: [2024, 2025]
        p.process_year = MagicMock(side_effect=[OSError("boom"), {"year": 2025}])
        with patch.object(hc, "build_es_client"), patch.object(hc, "log_index_stats", create=True):
            result = p.run()
        self.assertEqual((result["status"], result["failed_years"]), ("partial", [2024]))
        self.assertEqual(p.process_year.call_count, 2)


class SearchClientTests(unittest.TestCase):
    def build(self, error):
        client = MagicMock()
        client.info.side_effect = error
        with patch.object(esc, "Elasticsearch", return_value=client), \
                patch.dict("os.environ", {"ES_URL": "http://es.invalid", "ES_API_KEY": "k"}):
            return esc.build_es_client(), client

    def test_a_key_without_cluster_permission_is_accepted(self):
        es, client = self.build(AuthorizationException("403", MagicMock(status=403), {}))
        self.assertIs(es, client)

    def test_an_unreachable_cluster_still_stops(self):
        with self.assertRaises(SystemExit):
            self.build(ConnectionError("no route"))


# ── resume, stale rows and completeness ────────────────────────────────────────

class TempTracker(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.conn = tracker.get_conn(Path(tmp.name) / "t.db")
        self.addCleanup(self.conn.close)


class ResumeTests(TempTracker):
    MERGE = "pipelines.scrape.hc.storage_index.merge_inventory_fs"

    def setUp(self):
        super().setUp()
        self.index = StorageIndex([
            Dataset(self.conn, "P", PDF, ".pdf", "c", year_relative=False)])

    def add(self, year, n):
        tracker.file_insert(self.conn, f"year={year}/court=1_1/bench=b/{n}.pdf",
                            "P", 1, "")

    def cursor(self):
        return next((t for c, _, t in tracker.all_progress(self.conn) if c == "1~1"),
                    None)

    def test_a_kill_during_a_flush_loses_no_flag(self):
        for year in (2022, 2023, 2024):
            self.add(year, 1)
        with patch(self.MERGE, side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.index.flush_inventories(FakeFS())
        self.assertEqual(tracker.dirty_years(self.conn, "P"), [2022, 2023, 2024])

    def test_one_failed_partition_does_not_hold_up_the_others(self):
        for year in (2022, 2023):
            self.add(year, 1)
        with patch(self.MERGE, side_effect=[OSError("x"), 1]):
            self.assertEqual(self.index.flush_inventories(FakeFS()), 1)
        self.assertEqual(tracker.dirty_years(self.conn, "P"), [2022])

    def test_an_upload_during_a_flush_keeps_the_flag(self):
        self.add(2024, 1)

        def merge(*args, **kw):
            self.add(2024, 2)
            return 1

        with patch(self.MERGE, merge):
            self.index.flush_inventories(FakeFS())
        self.assertEqual(tracker.dirty_years(self.conn, "P"), [2024])

    def test_a_listing_drops_deleted_files_but_not_a_whole_year(self):
        for n in (1, 2):
            self.add(2024, n)
        fs = FakeFS({f"{PDF}/year=2024/court=1_1/bench=b/1.pdf": b"x"})
        self.index.ensure_synced(fs, 2024, force=True)
        self.assertEqual(tracker.paths_for_year(self.conn, "P", 2024),
                         ["year=2024/court=1_1/bench=b/1.pdf"])
        for n in range(30):
            self.add(2023, n)
        self.index.ensure_synced(FakeFS(), 2023, force=True)
        self.assertEqual(len(tracker.paths_for_year(self.conn, "P", 2023)), 30)

    def test_a_file_uploaded_during_the_listing_is_kept(self):
        fs = FakeFS()
        fs.get_paths = lambda **kw: self.add(2024, 7) or []
        self.index.ensure_synced(fs, 2024, force=True)
        self.assertEqual(len(tracker.paths_for_year(self.conn, "P", 2024)), 1)

    def test_a_narrow_first_run_does_not_hide_earlier_dates(self):
        for month in ("2024-01", "2008-01"):
            self.assertIsNone(self.cursor())
            tracker.mark_window_done(self.conn, "1~1", f"{month}-01", f"{month}-31",
                                     first="2008-01-01")
        self.assertEqual(self.cursor(), "2008-01-31")

    def test_the_cursor_never_passes_today(self):
        today = date.today().isoformat()
        tracker.mark_window_done(self.conn, "1~1", "2024-01-01", "2099-12-31")
        self.assertEqual(self.cursor(), today)
        with self.conn:
            self.conn.execute("UPDATE scrape_progress SET scraped_through='2099-12-31'")
        self.assertLess(hc_run._resolve_start_date("1~1", self.conn, None), today)


class CompletenessTests(TempTracker):
    """_scrape_court over a fake portal: pages of rows and an announced total."""

    def scraper(self, rows, total, page=1000, handle=None):
        s = downloader.CourtScraper.__new__(downloader.CourtScraper)
        s.court_code, s.court_s3, s.conn, s.seen = "1~1", "1_1", self.conn, set()
        s.dist_code = s.limit = None
        s.max_attempts, s.dry_run = 3, False
        s._stop, s._statuses = threading.Event(), {}
        s._upload_streak = s._completed = s._since_refresh = 0
        s.stats = MagicMock()
        s.missing = s._announced = s.walked = s.lost = 0
        s.empty_unconfirmed = s._total_given = False
        s._dead = {}
        s._month = ""
        s._ensure_session = lambda: None
        if handle:
            s._handle = handle
        self.offsets = []

        def request(method, url, payload):
            at = int(payload["iDisplayStart"])
            self.offsets.append(at)
            report = {"aaData": rows[at:at + page]}
            if total is not None:
                report["iTotalRecords"] = total
            return SimpleNamespace(status_code=200, json=lambda: {"reportrow": report})

        s.session = SimpleNamespace(app_token="t", request_api=request)
        return s

    def scrape(self, s):
        hc_run._scrape_court("1~1", [s], self.conn, "2024-01-01", "2024-01-31",
                             False, True, "")

    def windows(self):
        return self.conn.execute("SELECT COUNT(*) FROM windows_done").fetchone()[0]

    def test_a_truncated_or_wrongly_empty_answer_is_not_finished(self):
        for rows in ([["1", "a"], ["2", "b"]], []):
            with self.assertRaises(downloader.SearchError):
                self.scrape(self.scraper(rows, 500, handle=lambda j, i: True))
            self.assertEqual(self.windows(), 0)

    def test_short_pages_are_walked_to_the_end(self):
        rows = [[str(n), f"row {n}"] for n in range(5)]
        self.scrape(self.scraper(rows, 5, page=2, handle=lambda j, i: True))
        self.assertEqual((self.offsets, self.windows()), ([0, 2, 4, 5], 1))

    def test_a_portal_that_gives_no_total_still_finishes(self):
        self.scrape(self.scraper([["1", "a"]], None, handle=lambda j, i: True))
        self.assertEqual(self.windows(), 1)

    def test_a_judgment_without_a_date_is_retried_by_month(self):
        tracker.record_failure(self.conn, "x", "1~1", "", "2024-01", "error", "", "",
                               False, 3)
        s = self.scraper([], 0)
        s._month = "2024-01"
        s._process = MagicMock(side_effect=downloader.DocFailure("pdf_fail", ""))
        s._handle(downloader.Judgment(key="1_1/y", html="", fragment="f", bench="b",
                                      year=2024, decision_date=None), 0)
        self.assertEqual(tuple(self.conn.execute(
            "SELECT status, decision_date FROM failures WHERE doc_key='1_1/y'"
        ).fetchone()), ("retry", "2024-01"))

    def test_an_undated_retry_searches_its_whole_month(self):
        tracker.record_failure(self.conn, "k", "1~1", "", "2023-02", "error", "", "",
                               False, 3)
        walked = []
        self.scrape(SimpleNamespace(seen=set(), missing=0, walked=0, lost=0,
                                    empty_unconfirmed=False, walk=lambda a, b: walked.append((a, b)) or True))
        self.assertIn(("2023-02-01", "2023-02-28"), walked)
        self.assertEqual(self.conn.execute(
            "SELECT reason FROM failures").fetchone()[0], "not_returned")


if __name__ == "__main__":
    unittest.main()
