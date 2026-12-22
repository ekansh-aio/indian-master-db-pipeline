"""India Code acts through API Setu: offline, against a fake API and storage."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.indiacode_api as api
from core.acts_scrape import NeedsReview, load_metadata

OLD = "https://www.indiacode.nic.in/bitstream/123456789"


def stored(handle, name, number, year, pdf, doc_id=None):
    return {"doc_id": doc_id or f"SA_goa_{handle}", "act_name": name, "act_number": number,
            "year": year, "handle_id": f"123456789/{handle}",
            "pdf_url": f"{OLD}/{handle}/1/{pdf}" if pdf else ""}


def listed(handle, name, number, year, *pdfs):
    files = [{"name": p, "uuid": f"{handle:08x}-{i}"} for i, p in enumerate(pdfs)]
    value = lambda v: [{"value": v}]
    return {"handle": f"123456789/{handle}", "uuid": str(handle),
            "metadata": {"dc.title": value(name), "dc.identifier.act_number": value(number),
                         "dc.date.act_year": value(str(year))},
            "_embedded": {"bundles": {"_embedded": {"bundles": [
                {"name": "TEXT", "_embedded": {"bitstreams": {"_embedded": {"bitstreams": [
                    {"name": "x.pdf.txt", "uuid": "0"}]}}}},
                {"name": "ORIGINAL", "_embedded": {"bitstreams": {"_embedded": {
                    "bitstreams": files}}}}]}}}}


# The same acts on the old and the new site, as seen in December 2026
PAIRS = [
    (stored(19543, "The Extending certain Acts to Straits Settlement , 1852", "14", 1852, "a1852-14.pdf"),
     listed(496687, "Extending certain Acts to Straits Settlement , 1852", "14", 1852, "H1852-14.pdf", "a1852-14.pdf")),
    (stored(21643, "The Code of Comunidades of 1961", "2070", 1961, "code_%28amended%29_%281%29.pdf"),
     listed(553750, "Code of Comunidades of 1961", "2070", 1961, "code_(amended)_(1).pdf")),
    (stored(8424, "The Enactment No. 1984 dated 14-4-1960", "0", 1960, "ocrprovidoria.pdf"),
     listed(553584, "Enactment No. 1984 dated 14-4-1960", "0", 1960, "ocrprovidoria.pdf")),
    (stored(7110, "The ADICHUNCHANAGIRI UNIVERSITY ACT, 2012", "18", 2013, "18of2013%28e%29.pdf"),
     listed(563771, "ADICHUNCHANAGIRI UNIVERSITY ACT, 2012", "18", 2013, "18of2013(e).pdf")),
]


class FakeAPI:
    """Answers like the DSpace API behind API Setu."""

    def __init__(self, acts):
        self.acts, self.calls, self.fail, self.page_size = acts, [], {}, None

    def get(self, url, params, timeout, allow_redirects):
        assert url.startswith(api.API_ROOT) and not allow_redirects
        path = url[len(api.API_ROOT):]
        self.calls.append(path)
        if self.fail.get(path, 0):
            self.fail[path] -= 1
            return SimpleNamespace(status_code=500, headers={})
        if path.endswith("/content"):
            body = b"%PDF-" + path.encode() + b" " * 2000
            return SimpleNamespace(status_code=200, headers={},
                                   iter_content=lambda chunk_size: iter([body]))
        if path == "/core/communities":
            data = {"_embedded": {"communities": [{"name": "Goa", "uuid": "g"},
                                                  {"name": "CENTRAL", "uuid": "c"}]}}
        elif path.endswith("/collections"):
            data = {"_embedded": {"collections": [{"name": "Act Amendments", "uuid": "am"},
                                                  {"name": "Acts", "uuid": "acts-g"}]}}
        else:
            assert path == "/discover/search/objects" and params["scope"] == "acts-g"
            n, size = params["page"], self.page_size or params["size"]
            part = self.acts[n * size:(n + 1) * size]
            data = {"_embedded": {"searchResult": {
                "_embedded": {"objects": [{"_embedded": {"indexableObject": a}} for a in part]},
                "page": {"number": n, "size": size, "totalElements": len(self.acts),
                         "totalPages": -(-len(self.acts) // size)}}}}
        return SimpleNamespace(status_code=200, headers={}, json=lambda: data)


class FakeStorage:
    def __init__(self, acts, processed=True):
        self.files = {f"app/{a['doc_id']}.json": json.dumps({**a, "text": "x" * 9000}).encode()
                      for a in acts}
        self.processed = [f"processed/{a['doc_id']}.json" for a in acts] if processed else []
        self.reads = 0

    def get_paths(self, path, recursive):
        return [SimpleNamespace(name=n, is_directory=False, content_length=9000)
                for n in [*self.files, *self.processed] if n.startswith(path + "/")]

    def get_file_client(self, path):
        def download_file(offset, length):
            self.reads += 1
            return io.BytesIO(self.files[path][offset:offset + length])
        client = SimpleNamespace(download_file=lambda **k: SimpleNamespace(
            readall=download_file(**k).read))
        return client


class ScrapeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for target in ("core.indiacode_api.time.sleep", "core.acts_scrape.time.sleep"):
            nap = patch(target)
            nap.start()
            self.addCleanup(nap.stop)

    def scrape(self, server, storage, **kwargs):
        ok = api.scrape_collection(server, "Goa", self.dir, storage, "app", "processed",
                                   extra={"state": "goa"}, **kwargs)
        return ok, json.loads((self.dir / "scrape_status.json").read_text(encoding="utf-8"))

    def handles(self):
        return [m["handle_id"] for m in load_metadata(self.dir / "metadata.jsonl")]

    def test_known_acts_keep_their_ids_and_only_the_new_act_is_downloaded(self):
        new = listed(600001, "Goa New Act, 2026", "3", 2026, "new.pdf")
        server = FakeAPI([n for _, n in PAIRS] + [new])
        storage = FakeStorage([o for o, _ in PAIRS])
        ok, status = self.scrape(server, storage)
        self.assertTrue(ok, status)
        self.assertEqual(self.handles(), [o["handle_id"] for o, _ in PAIRS] + ["123456789/600001"])
        self.assertEqual([p.name for p in self.dir.glob("*.pdf")], ["Goa New Act, 2026.pdf"])
        meta = load_metadata(self.dir / "metadata.jsonl")[-1]
        self.assertEqual((meta["state"], meta["year"], meta["act_number"]), ("goa", 2026, "3"))
        self.assertTrue(meta["pdf_url"].startswith("https://indiacode.gov.in/bitstreams/"))
        # A second run finds nothing to do, and does not read storage again
        reads = storage.reads
        ok, status = self.scrape(server, storage)
        self.assertTrue(ok, status)
        self.assertEqual((status["new_acts"], status["new_pdfs"], storage.reads), (0, 0, reads))

    def test_a_new_act_is_recognised_after_it_was_stored(self):
        new = listed(600001, "Goa New Act, 2026", "3", 2026, "new.pdf")
        self.scrape(FakeAPI([new]), FakeStorage([]))
        meta = load_metadata(self.dir / "metadata.jsonl")[0]
        (self.dir / "metadata.jsonl").unlink()
        storage = FakeStorage([{k: meta[k] for k in api.FIELDS if k in meta} | {"doc_id": "SA_goa_600001"}])
        ok, _ = self.scrape(FakeAPI([new]), storage)
        self.assertTrue(ok)
        self.assertEqual(self.handles(), ["123456789/600001"])

    def test_every_page_is_read(self):
        server = FakeAPI([listed(600000 + i, f"Act {i}", str(i), 2000, f"{i}.pdf")
                          for i in range(250)])
        ok, status = self.scrape(server, FakeStorage([]), metadata_only=True)
        self.assertTrue(ok, status)
        self.assertEqual(len(set(self.handles())), 250)

    def test_smaller_pages_than_asked_for_are_not_trusted(self):
        server = FakeAPI([PAIRS[0][1]] * 60)
        server.page_size = 20
        ok, status = self.scrape(server, FakeStorage([]))
        self.assertFalse(ok)
        self.assertTrue(status["failed_pages"])

    def test_an_act_the_paging_left_out_is_noticed(self):
        ok, status = self.scrape(FakeAPI([PAIRS[0][1]] * 2), FakeStorage([]))
        self.assertFalse(ok)
        self.assertIn("only 1 were seen", status["note"])

    def test_a_short_failure_is_ridden_out_and_a_lasting_one_reported(self):
        server = FakeAPI([n for _, n in PAIRS])
        server.fail = {"/discover/search/objects": 2, "/core/communities": 1}
        self.assertTrue(self.scrape(server, FakeStorage([]))[0])
        server.fail = {"/discover/search/objects": 99}
        ok, status = self.scrape(server, FakeStorage([]))
        self.assertFalse(ok)
        self.assertEqual(status["failed_pages"], [0, 100, 200])

    def test_an_unclear_act_waits_for_a_decision(self):
        old = stored(50, "The Goa Land Act, 1990", "7", 1990, "land.pdf")
        doubtful = listed(600002, "Goa Land Act, 1990", "8", 1990, "other.pdf")
        server, storage = FakeAPI([doubtful]), FakeStorage([old])
        ok, status = self.scrape(server, storage)
        self.assertFalse(ok)
        self.assertIn("SA_goa_50", status["needs_review"][0]["why"])
        self.assertEqual(self.handles(), [])
        for decision, saved in (("same", []), ("new", ["123456789/600002"])):
            (self.dir / api.REVIEW_FILE).write_text(json.dumps({"123456789/600002": decision}))
            ok, status = self.scrape(FakeAPI([doubtful, PAIRS[1][1]]), storage)
            self.assertTrue(ok, status)
            self.assertEqual([h for h in self.handles() if h.endswith("600002")], saved)

    def test_an_act_whose_id_clashes_with_a_known_one_is_not_dropped_quietly(self):
        old = stored(77, "The Goa Excise Act, 1996", "4", 1996, "excise.pdf")
        (self.dir / "metadata.jsonl").write_text(json.dumps(old) + "\n", encoding="utf-8")
        for name in ("Goa Fisheries Act, 2001", ""):      # another act, and an unreadable one
            ok, status = self.scrape(FakeAPI([listed(77, name, "9", 2001, "f.pdf")]),
                                     FakeStorage([old]))
            self.assertFalse(ok)
            self.assertEqual(len(status["needs_review"]) + len(status["failed_acts"]), 1)

    def test_an_old_pdf_link_is_followed_to_the_new_one(self):
        old, new = PAIRS[1]
        (self.dir / "metadata.jsonl").write_text(json.dumps(old) + "\n", encoding="utf-8")
        ok, status = self.scrape(FakeAPI([new]), FakeStorage([]))
        self.assertTrue(ok, status)
        self.assertEqual(status["new_pdfs"], 1)

    def test_acts_listed_without_their_files_stop_the_run_with_the_reason(self):
        act = {k: v for k, v in PAIRS[0][1].items() if k != "_embedded"}
        with self.assertRaisesRegex(api.NoFileList, "which PDF belongs"):
            self.scrape(FakeAPI([act]), FakeStorage([]))
        self.assertEqual(self.handles(), [])

    def test_a_refused_key_stops_at_once(self):
        server = FakeAPI([])
        server.get = lambda *a, **k: SimpleNamespace(status_code=401, headers={})
        with self.assertRaises(api.AccessError):
            self.scrape(server, FakeStorage([]))

    def test_without_a_key_nothing_is_requested(self):
        with patch.dict(api.os.environ, {"APISETU_CLIENT_ID": "", "APISETU_API_KEY": ""}):
            with self.assertRaises(api.AccessError):
                api.make_session()


class MatchTests(unittest.TestCase):
    def match(self, acts, new):
        return api.KnownActs(acts).match(api.act_metadata(new))

    def test_the_same_act_under_a_new_id(self):
        acts = [o for o, _ in PAIRS]
        for old, new in PAIRS:
            self.assertEqual(self.match(acts, new), old["handle_id"])

    def test_different_acts_with_the_same_number_and_year_stay_apart(self):
        old = stored(1, "The Goa Excise Act, 1996", "4", 1996, "excise.pdf")
        self.assertIsNone(self.match([old], listed(9, "Goa Fisheries Act, 1996", "4", 1996, "f.pdf")))

    def test_an_id_that_now_means_another_act_is_not_reused(self):
        old = stored(77, "The Goa Excise Act, 1996", "4", 1996, "excise.pdf")
        with self.assertRaises(NeedsReview):
            self.match([old], listed(77, "Goa Fisheries Act, 2001", "9", 2001, "f.pdf"))

    def test_two_listed_acts_never_share_one_of_ours(self):
        old, new = PAIRS[0]
        known = api.KnownActs([old])
        known.match(api.act_metadata(new))
        with self.assertRaises(NeedsReview):
            known.match(api.act_metadata({**new, "handle": "123456789/700000"}))

    def test_hindi_pdfs_are_not_taken_for_english_ones(self):
        for name in ("H1852-14.pdf", "hindi_act.pdf"):
            self.assertFalse(api.act_metadata(listed(1, "A", "1", 2000, name))["pdf_exists"])
        self.assertTrue(api.act_metadata(listed(1, "A", "1", 2000, "health.pdf"))["pdf_exists"])


if __name__ == "__main__":
    unittest.main()
