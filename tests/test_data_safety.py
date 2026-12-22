"""
Nothing is lost quietly: Elasticsearch outages, failed uploads and the chunk scores top-K selection depends on.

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
