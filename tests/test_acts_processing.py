"""
Central and State Acts processing: what is skipped, what is deferred, where it is written.

Offline: storage, chunker and models are stand-ins. PDFs are made in a temporary folder.
"""
import contextlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
import numpy as np
from azure.core.exceptions import AzureError, ResourceNotFoundError

import pipeline.process_central_acts as central
import pipeline.process_state_acts as state
from core.acts_store import Deferred, stored_ids
from core.adls_paths import get_processed_root, get_app_root

ENGLISH = "The Authority shall keep a register of every licence granted under this Act. " * 4
HINDI = "इस अधिनियम के अधीन दी गई प्रत्येक अनुज्ञप्ति का रजिस्टर रखा जाएगा। " * 20


def make_pdf(path: Path, pages: int = 3, text: str = ENGLISH) -> None:
    """A PDF with a text layer, or with blank pages (looks scanned) when text is empty."""
    doc = fitz.open()
    for _ in range(pages):
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(36, 36, 560, 800), text, fontsize=9)
    doc.save(str(path))
    doc.close()


class Item:
    def __init__(self, name, size, is_directory=False):
        self.name, self.content_length, self.is_directory = name, size, is_directory


class FakeStorage:
    """Stands in for ADLSUploader and its file system client."""

    def __init__(self, files=None, list_error=None):
        self.files = dict(files or {})  # path -> size
        self.docs = {}                  # path -> uploaded doc
        self.list_error = list_error
        self.file_system_client = self

    def get_paths(self, path, recursive=True):
        if self.list_error:
            raise self.list_error
        found = [Item(n, s) for n, s in self.files.items() if n.startswith(path + "/")]
        if not found:
            raise ResourceNotFoundError("missing")
        return found

    def upload_json_file(self, data, adls_path, overwrite=True):
        self.docs[adls_path] = data
        self.files[adls_path] = len(json.dumps(data))
        return True


class FakeChunker:
    chunks = 3

    def __init__(self, **kwargs):
        FakeChunker.kwargs = kwargs

    def split(self, text):
        return [{"chunk_id": i, "text": text[:50]} for i in range(self.chunks)], None

    def encode_batch(self, texts):
        return np.zeros((len(texts), 384), dtype=np.float32)


class Cleaner:
    def clean(self, text):
        return text


class TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        FakeChunker.chunks = 3

    def meta(self, number=1, pdf=True, text=ENGLISH, name=None, url=True):
        name = name or f"Act {number}"
        if pdf:
            make_pdf(self.dir / f"{name}.pdf", text=text)
        return {"handle_id": f"123456789/{number}", "act_name": name, "year": 1990,
                "pdf_url": "https://example.org/a.pdf" if url else ""}


class StoredIdsTests(unittest.TestCase):
    def test_only_non_empty_documents_count(self):
        fs = FakeStorage({
            "processed/central_acts/1990/CA_1_1.json": 10,
            "processed/central_acts/1991/CA_1_2.json": 10,
            "processed/central_acts/1991/CA_1_3.json": 0,
            "processed/central_acts/1991/_inventory_es.json": 10,
        })
        self.assertEqual(stored_ids(fs, "processed/central_acts"), {"CA_1_1", "CA_1_2"})

    def test_missing_folder_is_empty(self):
        self.assertEqual(stored_ids(FakeStorage(), "state_acts/processed/state=goa"), set())

    def test_listing_error_is_raised(self):
        with self.assertRaises(AzureError):
            stored_ids(FakeStorage(list_error=AzureError("down")), "processed/central_acts")


class CentralActTests(TempDirTest):
    def run_act(self, meta, storage, stored=frozenset(), done=None):
        return central.process_act(meta, self.dir, FakeChunker(), Cleaner(), storage,
                                   set() if done is None else done, stored)

    def test_uploads_app_and_processed(self):
        storage = FakeStorage()
        self.assertTrue(self.run_act(self.meta(), storage))
        self.assertEqual(sorted(storage.docs), [
            "app/central_acts/1990/CA_123456789_1.json",
            "processed/central_acts/1990/CA_123456789_1.json",
        ])
        self.assertEqual(len(storage.docs["processed/central_acts/1990/CA_123456789_1.json"]["chunks"]), 3)

    def test_paths_match_the_upload_stage(self):
        self.assertEqual(central.ADLS_APP_PATH, get_app_root("central_acts"))
        self.assertEqual(central.ADLS_PROCESSED_PATH, get_processed_root("central_acts"))

    def assert_deferred(self, meta, storage=None, stored=frozenset()):
        storage = storage or FakeStorage()
        done = set()
        with self.assertRaises(Deferred):
            self.run_act(meta, storage, stored, done)
        self.assertEqual((storage.docs, done), ({}, set()))

    def test_listed_pdf_not_downloaded_is_deferred(self):
        self.assert_deferred(self.meta(pdf=False))

    def test_broken_pdf_is_deferred(self):
        meta = self.meta(pdf=False)
        (self.dir / "Act 1.pdf").write_bytes(b"<html>Service unavailable</html>")
        with patch.object(central.fitz, "open", side_effect=RuntimeError("broken")):
            self.assert_deferred(meta)

    def test_scanned_pdf_without_ocr_is_deferred(self):
        with patch.object(central, "_OCR_AVAILABLE", False):
            self.assert_deferred(self.meta(text=""))

    def test_act_with_no_pdf_is_stored_as_metadata(self):
        storage = FakeStorage()
        self.assertTrue(self.run_act(self.meta(pdf=False, url=False), storage))
        self.assertEqual(storage.docs["processed/central_acts/1990/CA_123456789_1.json"]["chunks"], [])

    def test_really_short_act_is_stored_as_metadata(self):
        storage = FakeStorage()
        self.assertTrue(self.run_act(self.meta(text="Repealed by a later enactment of Parliament. " * 2), storage))
        self.assertEqual(len(storage.docs), 2)

    def test_stored_copy_is_not_replaced_by_a_result_without_chunks(self):
        self.assert_deferred(self.meta(pdf=False, url=False), stored={"CA_123456789_1"})

    def run_main(self, storage, *args):
        argv = ["process.py", "--pdf-dir", str(self.dir), "--no-gpu", *args]
        env = {"ADLS_ACCOUNT_NAME": "x", "ADLS_ACCOUNT_KEY": "x", "ADLS_CONTAINER_NAME": "x"}
        with patch.object(sys, "argv", argv), patch.dict(os.environ, env), \
                patch.object(central, "SemanticChunker", FakeChunker), \
                patch.object(central, "ADLSUploader", lambda **kw: storage), \
                patch.object(central.torch.cuda, "is_available", return_value=False):
            central.main()

    def write_metadata(self, *metas):
        (self.dir / "metadata.jsonl").write_text(
            "".join(json.dumps(m) + "\n" for m in metas), encoding="utf-8")

    def test_stored_acts_are_skipped_unless_asked(self):
        self.write_metadata(self.meta(1), self.meta(2))
        storage = FakeStorage({"processed/central_acts/1836/CA_123456789_1.json": 10})
        self.run_main(storage)
        self.assertEqual({Path(p).stem for p in storage.docs}, {"CA_123456789_2"})
        self.assertEqual(FakeChunker.kwargs["device"], "cpu")

        storage.docs.clear()
        self.run_main(storage)
        self.assertEqual(storage.docs, {})

        self.run_main(storage, "--no-resume")
        self.assertEqual({Path(p).stem for p in storage.docs}, {"CA_123456789_1", "CA_123456789_2"})

    def test_deferred_act_does_not_stop_the_run(self):
        self.write_metadata(self.meta(1, pdf=False), self.meta(2))
        storage = FakeStorage()
        self.run_main(storage)
        self.assertEqual({Path(p).stem for p in storage.docs}, {"CA_123456789_2"})

    def test_listing_failure_stops_before_any_upload(self):
        self.write_metadata(self.meta(1))
        storage = FakeStorage(list_error=AzureError("down"))
        with self.assertRaises(AzureError):
            self.run_main(storage)
        self.assertEqual(storage.docs, {})

    def test_without_a_gpu_the_flag_is_required(self):
        self.write_metadata(self.meta(1))
        with patch.object(sys, "argv", ["process.py", "--pdf-dir", str(self.dir)]), \
                patch.object(central.torch.cuda, "is_available", return_value=False), \
                self.assertRaises(SystemExit):
            central.main()


class Translator:
    def __init__(self, error=None):
        self.error = error

    def translate(self, text, lang):
        if self.error:
            raise self.error
        return ENGLISH * 3


class StateActTests(TempDirTest):
    def context(self, storage, translator=None, stored=frozenset()):
        return state._ProcessContext(
            gpu_lock=threading.Lock(), progress_lock=threading.Lock(), done_ids=set(),
            chunker=FakeChunker(), cleaner=Cleaner(), uploader=storage,
            surya_ocr=None, translator=translator, stored=stored)

    def assert_deferred(self, meta, **kwargs):
        storage = FakeStorage()
        ctx = self.context(storage, **kwargs)
        with self.assertRaises(Deferred):
            state.process_act(meta, self.dir, "goa", ctx)
        self.assertEqual((storage.docs, ctx.done_ids), ({}, set()))

    @contextlib.contextmanager
    def extracted(self, text, language):
        with patch.object(state, "_pymupdf_extract", return_value=(text, 3)), \
                patch.object(state, "_detect_language", return_value=(language, 0.9)):
            yield

    def test_writes_where_the_upload_stage_reads(self):
        storage = FakeStorage()
        self.assertTrue(state.process_act(self.meta(), self.dir, "goa", self.context(storage)))
        self.assertEqual(sorted(storage.docs), [
            "state_acts/app/state=goa/year=1990/SA_goa_1.json",
            "state_acts/processed/state=goa/year=1990/SA_goa_1.json",
        ])
        self.assertEqual(state.ADLS_APP_PATH, get_app_root("state_acts"))
        self.assertEqual(state.ADLS_PROCESSED_PATH, get_processed_root("state_acts"))

    def test_wrapper_does_not_change_the_paths(self):
        import pipelines.scrape.state_acts.process as wrapper
        self.assertIs(wrapper.main, state.main)
        self.assertEqual(state.process_act.__module__, "pipeline.process_state_acts")

    def test_listed_pdf_not_downloaded_is_deferred(self):
        self.assert_deferred(self.meta(pdf=False))

    def test_broken_pdf_is_deferred(self):
        meta = self.meta(pdf=False)
        (self.dir / "Act 1.pdf").write_bytes(b"not a pdf")
        with patch.object(state.fitz, "open", side_effect=RuntimeError("broken")):
            self.assert_deferred(meta)

    def test_scanned_pdf_without_ocr_is_deferred(self):
        self.assert_deferred(self.meta(text=""))

    def test_really_short_act_needs_no_ocr(self):
        storage = FakeStorage()
        meta = self.meta(text="Repealed by a later enactment of the Legislature. " * 2)
        self.assertTrue(state.process_act(meta, self.dir, "goa", self.context(storage)))
        self.assertEqual(len(storage.docs), 2)

    def test_translation_unavailable_is_deferred(self):
        meta = self.meta()
        with self.extracted(HINDI, "hi"):
            self.assert_deferred(meta)

    def test_translation_failure_is_deferred(self):
        meta = self.meta()
        with self.extracted(HINDI, "hi"):
            self.assert_deferred(meta, translator=Translator(RuntimeError("out of memory")))

    def test_unidentified_non_english_text_is_deferred(self):
        meta = self.meta()
        with self.extracted(HINDI, "unknown"):  # langdetect not installed
            self.assert_deferred(meta, translator=Translator())

    def test_translated_act_is_stored(self):
        storage = FakeStorage()
        meta = self.meta()
        with self.extracted(HINDI, "hi"):
            self.assertTrue(state.process_act(meta, self.dir, "goa",
                                              self.context(storage, Translator())))
        self.assertTrue(storage.docs["state_acts/app/state=goa/year=1990/SA_goa_1.json"]["_is_translated"])

    def test_failed_batch_is_not_returned_untranslated(self):
        translator = state.IndicTranslator.__new__(state.IndicTranslator)
        with patch.object(translator, "_translate_batch", side_effect=ValueError("bad")), \
                self.assertRaises(RuntimeError):
            translator.translate(HINDI, "hi")

    def test_dry_run_records_nothing(self):
        ctx = self.context(None)
        self.assertTrue(state.process_act(self.meta(), self.dir, "goa", ctx))
        self.assertEqual(ctx.done_ids, set())

    def test_stored_copy_is_not_replaced_by_a_result_without_chunks(self):
        self.assert_deferred(self.meta(pdf=False, url=False), stored={"SA_goa_1"})

    def run_main(self, storage, *args):
        base = self.dir.parent
        argv = ["process.py", "--states", self.dir.name, "--pdf-dir", str(base),
                "--no-gpu", "--no-ocr", "--no-translate", *args]
        env = {"ADLS_ACCOUNT_NAME": "x", "ADLS_ACCOUNT_KEY": "x", "ADLS_CONTAINER_NAME": "x"}
        with patch.object(sys, "argv", argv), patch.dict(os.environ, env), \
                patch.object(state, "_setup_logging"), \
                patch.object(state, "SemanticChunker", FakeChunker), \
                patch.object(state, "ADLSUploader", lambda **kw: storage), \
                self.assertLogs(state.log, "INFO") as logs:
            state.main()
        return logs.output[-1]

    def write_metadata(self, *metas):
        (self.dir / "metadata.jsonl").write_text(
            "".join(json.dumps(m) + "\n" for m in metas), encoding="utf-8")

    def test_stored_acts_are_skipped_unless_asked(self):
        key = self.dir.name
        self.write_metadata(self.meta(1), self.meta(2), self.meta(3, pdf=False))
        storage = FakeStorage({f"state_acts/processed/state={key}/year=1861/SA_{key}_1.json": 10})
        summary = self.run_main(storage)
        self.assertIn("processed=1  skipped=1  deferred=1  failed=0", summary)
        self.assertEqual({Path(p).stem for p in storage.docs}, {f"SA_{key}_2"})

        self.assertIn("processed=0  skipped=2  deferred=1", self.run_main(storage))
        self.assertIn("processed=2  skipped=0  deferred=1", self.run_main(storage, "--no-resume"))

    def test_listing_failure_stops_before_any_upload(self):
        self.write_metadata(self.meta(1))
        storage = FakeStorage(list_error=AzureError("down"))
        with self.assertRaises(AzureError):
            self.run_main(storage)
        self.assertEqual(storage.docs, {})


if __name__ == "__main__":
    unittest.main()
