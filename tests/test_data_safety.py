"""
Nothing is lost quietly: acts index rebuilds, acts scrape gaps, Elasticsearch outages,
failed uploads and the chunk scores top-K selection depends on.

Offline. The Elasticsearch tests use the real client against tests/local/fake_es_server.py.
"""
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from elasticsearch import Elasticsearch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.elasticsearch_client as esc
import pipelines.process.hc as hc
import pipelines.process.sc as sc
import pipelines.scrape.central_acts.run as central
import pipelines.scrape.state_acts.run as state
from core import acts_scrape
from core.acts_scrape import PdfNames, load_metadata, save_pdf, walk_acts
from core.semantic_chunker import SemanticChunker
from local import fake_es_server as fake_es


# ── Elasticsearch ──────────────────────────────────────────────────────────────

class Handler(fake_es.H):
    down = False      # drop every connection, as a cluster that is restarting does

    def handle_one_request(self):
        if not Handler.down:
            super().handle_one_request()
        if Handler.down:
            self.close_connection = True

    def _dispatch(self, method):
        if Handler.down:
            self.close_connection = True
        else:
            super()._dispatch(method)


class ElasticCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fake_es.init_db(str(Path(tmp.name) / "es.sqlite"))
        self.addCleanup(lambda: fake_es.DB.close())
        Handler.down = False
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.es = Elasticsearch(f"http://127.0.0.1:{server.server_address[1]}", request_timeout=5)
        self.addCleanup(self.es.close)

    def count(self, index):
        return fake_es.DB.execute("SELECT COUNT(*) FROM docs WHERE idx=?", (index,)).fetchone()[0]


class OutageTests(ElasticCase):
    DOCS = [{"doc_id": f"d{i}"} for i in range(5)]

    def test_an_upload_continues_when_the_cluster_comes_back(self):
        self.es.indices.create(index="i", body={"mappings": {"properties": {}}})
        Handler.down = True
        naps = []

        def nap(seconds):
            naps.append(seconds)
            if len(naps) == 3:
                Handler.down = False

        with patch.object(esc.time, "sleep", nap):
            ok, failed, _ = esc.bulk_upload_with_retry(self.es, "i", self.DOCS)
        self.assertEqual((ok, failed, self.count("i")), (5, 0, 5))
        self.assertEqual(naps, [2.0, 4.0, 8.0])

    def test_waiting_has_an_end_and_the_error_is_not_hidden(self):
        Handler.down = True
        with patch.object(esc.time, "sleep"), patch.object(esc, "OUTAGE_SECONDS", 20):
            with self.assertRaises(esc.TransportError):
                esc.bulk_mget_exists(self.es, "i", ["a"])

    def test_overloaded_documents_are_waited_for_but_bad_ones_are_not(self):
        def refusal(status):
            return 0, [{"index": {"_id": "d0", "status": status}}]

        answers = [refusal(429)] * 6 + [(1, [])]
        with patch.object(esc, "es_bulk", side_effect=answers), patch.object(esc.time, "sleep"):
            self.assertEqual(
                esc.bulk_upload_with_retry(None, "i", self.DOCS[:1]), (1, 0, set()))
        with patch.object(esc, "es_bulk", side_effect=[refusal(400)] * 3) as bulk, \
                patch.object(esc.time, "sleep"):
            self.assertEqual(
                esc.bulk_upload_with_retry(None, "i", self.DOCS[:1]), (0, 1, {"d0"}))
            self.assertEqual(bulk.call_count, 3)


class ActsIndexTests(ElasticCase):
    """The live acts indexes are in use: no option may empty or delete them."""

    def acts(self, root, n):
        docs = {f"{root}/A{i}.json": {"doc_id": f"A{i}", "act_name": "x", "chunks": []}
                for i in range(n)}
        docs[f"{root}/_inventory_es.json"] = {"files": []}
        fetcher = MagicMock()
        fetcher.list_files_iter.side_effect = \
            lambda path, **k: iter([p for p in docs if p.startswith(path + "/")])
        fetcher.read_json_file.side_effect = lambda p: docs[p]
        return fetcher, docs

    def go(self, module, fetcher, **kwargs):
        if module is state:
            kwargs.setdefault("states", list(state.ALL_STATES))
        self.saved = []
        with patch.object(module, "build_es_client", return_value=self.es), \
                patch.object(module, "upload_inventory_es",
                             lambda *a, **k: self.saved.append(a[3])):
            return module.run_es_stage(fetcher, **kwargs)

    ROOTS = ((central, f"{central.ADLS_BASE_PATH}/2020"),
             (state, f"{state.ADLS_BASE_PATH}/state=goa/year=2020"))

    def test_a_rebuild_fills_a_new_index_and_leaves_the_live_one(self):
        for module, root in self.ROOTS:
            with self.subTest(module.COLLECTION):
                live = module.INDEX_NAME
                fetcher, _ = self.acts(root, 4)
                self.assertEqual(self.go(module, fetcher)["uploaded"], 4)
                self.assertEqual(self.saved, [{"A0", "A1", "A2", "A3"}])
                stats = self.go(module, fetcher, recreate_index=True)
                self.assertTrue(stats["index"].startswith(f"{live}_rebuild_"))
                self.assertEqual((stats["uploaded"], stats["errors"]), (4, 0))
                self.assertEqual((self.count(live), self.count(stats["index"])), (4, 4))
                self.assertEqual(self.saved, [])   # inventory still describes the live index

    def test_documents_missing_from_the_index_are_found_whatever_the_records_say(self):
        fetcher, docs = self.acts(self.ROOTS[0][1], 4)
        self.go(central, fetcher)
        docs[f"{self.ROOTS[0][1]}/_inventory_es.json"]["files"] = ["A0", "A1", "A2", "A3"]
        fake_es.DB.execute("DELETE FROM docs WHERE id='A2'")
        self.assertEqual(self.go(central, fetcher)["uploaded"], 1)
        self.assertEqual(self.go(central, fetcher)["uploaded"], 0)

    def test_an_unreadable_act_is_an_error_not_a_silence(self):
        fetcher, docs = self.acts(self.ROOTS[0][1], 3)
        docs[f"{self.ROOTS[0][1]}/A1.json"] = None
        stats = self.go(central, fetcher)
        self.assertEqual((stats["uploaded"], stats["errors"]), (2, 1))

    def test_a_partial_state_rebuild_is_refused(self):
        with self.assertRaises(ValueError):
            self.go(state, MagicMock(), states=["goa"], recreate_index=True)

    def test_an_index_with_documents_is_never_dropped(self):
        self.go(central, self.acts(self.ROOTS[0][1], 2)[0])
        with self.assertRaises(RuntimeError):
            esc.ensure_index(self.es, central.INDEX_NAME, central.SCHEMA_PATH, recreate=True)
        self.assertEqual(self.count(central.INDEX_NAME), 2)

    def test_the_acts_code_cannot_delete(self):
        root = Path(__file__).resolve().parent.parent
        for name in ("core/acts_es.py", "pipelines/scrape/central_acts/run.py",
                     "pipelines/scrape/state_acts/run.py"):
            self.assertNotIn(".delete(", (root / name).read_text(encoding="utf-8"), name)


# ── acts scrape ────────────────────────────────────────────────────────────────

class WalkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.pages = {o: ([self.url(o + i) for i in range(3)], o < 400) for o in (0, 200, 400)}
        self.broken: set = set()     # offsets, URLs and PDF links that fail
        self.act_fetches: list = []
        nap = patch.object(acts_scrape.time, "sleep")
        nap.start()
        self.addCleanup(nap.stop)

    @staticmethod
    def url(n):
        return f"https://x.example/handle/123456789/{n}?view_type=browse"

    def act(self, url):
        self.act_fetches.append(url)
        if url in self.broken:
            return None
        handle = acts_scrape.handle_of(url)
        return {"handle_id": handle, "act_name": f"Act {handle[-3:]}", "year": 2000,
                "pdf_url": f"pdf/{handle}", "pdf_exists": True}

    def pdf(self, url, dest):
        if url in self.broken:
            return False
        dest.write_bytes(b"%PDF-" + url.encode() + b" " * 2000)
        return True

    def walk(self, **kwargs):
        self.act_fetches = []
        return walk_acts(self.dir, lambda o: None if o in self.broken else
                         self.pages.get(o, ([], False)), self.act, self.pdf, **kwargs)

    def saved(self):
        return json.loads((self.dir / acts_scrape.STATUS_FILE).read_text(encoding="utf-8"))

    def test_gaps_are_recorded_and_the_next_run_fills_only_them(self):
        self.broken = {200, self.url(1), "pdf/123456789/402"}
        first = self.walk()
        self.assertFalse(first["complete"])
        self.assertEqual(first["failed_pages"], [200])
        self.assertEqual(first["failed_acts"], [self.url(1)])
        self.assertEqual(first["failed_pdfs"], ["pdf/123456789/402"])
        self.assertEqual(self.saved(), first)
        self.broken = set()
        second = self.walk()
        self.assertTrue(second["complete"])
        self.assertEqual((second["new_acts"], second["new_pdfs"]), (4, 5))
        self.assertEqual(len(self.act_fetches), 4)   # known acts are not fetched again
        self.assertEqual(len(load_metadata(self.dir / "metadata.jsonl")), 9)

    def test_a_site_that_lists_nothing_is_not_a_success(self):
        self.pages = {}
        status = self.walk()
        self.assertFalse(status["complete"])
        self.assertIn("no acts at all", status["note"])

    def test_a_crash_leaves_an_incomplete_status(self):
        with patch.object(self, "act", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.walk()
        self.assertFalse(self.saved()["complete"])

    def test_a_line_cut_short_costs_only_that_act(self):
        self.walk()
        path = self.dir / "metadata.jsonl"
        path.write_bytes(path.read_bytes()[:-20])
        self.assertTrue(self.walk()["complete"])
        self.assertEqual(len({m["handle_id"] for m in load_metadata(path)}), 9)

    def test_two_acts_with_one_name_keep_their_own_pdfs(self):
        same = [{"handle_id": f"1/{i}", "act_name": "Appropriation Act", "year": 2000,
                 "pdf_url": f"pdf/{i}", "pdf_exists": True} for i in (1, 2)]
        self.pages = {0: ([self.url(1), self.url(2)], False)}
        by_url = {self.url(1): {**same[0], "handle_id": "123456789/1"},
                  self.url(2): {**same[1], "handle_id": "123456789/2"}}
        with patch.object(self, "act", by_url.get):
            self.walk()
        names = PdfNames()
        files = [names.name(m) for m in load_metadata(self.dir / "metadata.jsonl")]
        self.assertEqual(len(set(files)), 2)
        for i, name in enumerate(files, 1):
            self.assertIn(f"pdf/{i}".encode(), (self.dir / name).read_bytes())

    def test_a_broken_download_leaves_no_file(self):
        def cut_off(chunk_size):
            yield b"%PDF-1.4"
            raise OSError("connection lost")

        for body in (cut_off, lambda chunk_size: iter([b"<html>error</html>"])):
            with self.assertRaises((OSError, ValueError)):
                save_pdf(MagicMock(iter_content=body), self.dir / "a.pdf")
            self.assertEqual(list(self.dir.iterdir()), [])


# ── judgments ──────────────────────────────────────────────────────────────────

class ScoreTests(unittest.TestCase):
    """The June 2026 rewrite left doc_similarity at 0, so top-K took the first chunks."""

    def chunker(self):
        c = SemanticChunker.__new__(SemanticChunker)
        c.encode_batch = lambda texts: np.array(
            [[t.count("land") + .01, t.count("tax") + .01] for t in texts], dtype=np.float32)
        return c

    def test_chunks_are_scored_against_their_own_document(self):
        a, b = self.chunker().score_chunks(
            [("land land land tax", ["land", "tax"]), ("tax", ["land", "tax", "tax"])])
        self.assertGreater(a[0], a[1])
        self.assertLess(b[0], b[1])
        self.assertEqual((len(a), len(b)), (2, 3))

    def pipeline(self, module, collection):
        p = module.JudgmentPipeline.__new__(module.JudgmentPipeline)
        p.collection, p.gpu, p.no_resume = collection, False, False
        p.doc_type_config = {"name": "test"}
        p.fetcher, p.uploader = MagicMock(), MagicMock()
        p.role_classifier = MagicMock()
        p.role_classifier.predict.side_effect = \
            lambda texts, **k: [{"role": "Facts", "confidence": 1.0} for _ in texts]
        c = self.chunker()
        c._split_sentences = lambda text: text.split(". ")
        c.assemble_chunks_cpu = lambda text, sents, embs: (
            [{"text": s, "doc_similarity": 0.0} for s in sents], list(sents))
        p.semantic_chunker = c
        return p

    def run_one(self, module, collection, uploaded_ok=True):
        p = self.pipeline(module, collection)
        root = hc.get_app_path(collection, 2024)
        text = ". ".join(["tax"] * 14 + ["land land"] * 12) + " land" * 60
        p.fetcher.list_files_iter.return_value = [f"{root}/a.json"]
        p.fetcher.read_json_file.side_effect = lambda path: {"judgment_text": text}
        out = []
        p.uploader.upload_json_file.side_effect = \
            lambda data, adls_path, overwrite: out.append(data) or uploaded_ok
        return p._run_chunk_pipeline(2024, {"a.json"}, root, "processed/x", set(), "inv"), out

    def test_stored_chunks_carry_the_score_and_top_k_uses_it(self):
        for module, collection in ((hc, "hc"), (sc, "sc")):
            with self.subTest(collection):
                stats, (chunks,) = self.run_one(module, collection)
                self.assertEqual(stats["chunk_errors"], 0)
                self.assertGreater(len({c["doc_similarity"] for c in chunks}), 1)
                picked = module.weighted_topk_selection(chunks, 12, role_weights=hc.ROLE_WEIGHTS)
                self.assertEqual(picked, list(range(14, 26)))   # not the first twelve

    def test_a_failed_upload_is_an_error(self):
        for module, collection in ((hc, "hc"), (sc, "sc")):
            with self.subTest(collection):
                stats, _ = self.run_one(module, collection, uploaded_ok=False)
                self.assertEqual((stats["adls_uploaded"], stats["chunk_errors"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
