import unittest
from unittest.mock import MagicMock

from pipelines.process.hc import JudgmentPipeline
from core.inventory import compute_deltas


class InventoryPathTests(unittest.TestCase):
    def test_hc_relative_paths_resume_delta(self):
        app_files = {
            "court=33_10/bench=hc_cis_mas/A.json",
            "court=33_10/bench=hc_cis_mas/B.json",
        }
        proc_files = {
            "court=33_10/bench=hc_cis_mas/A_all_chunks.json",
        }
        es_files = {"A"}

        delta1, delta2 = compute_deltas(app_files, proc_files, es_files, "hc", year=2025)

        self.assertEqual(delta1, {"court=33_10/bench=hc_cis_mas/B.json"})
        self.assertEqual(delta2, set())

    def test_hc_relative_paths_feed_delta2(self):
        app_files = set()
        proc_files = {
            "court=33_10/bench=hc_cis_mas/A_all_chunks.json",
            "court=33_10/bench=hc_cis_mas/B_all_chunks.json",
        }
        es_files = {"A"}

        _, delta2 = compute_deltas(app_files, proc_files, es_files, "hc", year=2025)

        self.assertEqual(delta2, {"court=33_10/bench=hc_cis_mas/B_all_chunks.json"})

    def test_hc_all_stage_adds_newly_chunked_docs_to_embed_delta(self):
        pipeline = JudgmentPipeline.__new__(JudgmentPipeline)
        pipeline.collection = "hc"
        pipeline.no_resume = False
        pipeline.stage = "all"
        pipeline.es_index = "hc_judgements"
        pipeline.doc_type_config = {}
        pipeline.processed_root = "processed/High_Court_Judgements"
        pipeline.schema_path = "schemas/hc.json"
        pipeline.fetcher = MagicMock()

        pipeline._run_chunk_pipeline = MagicMock(return_value={
            "processed": 1,
            "adls_uploaded": 1,
            "total_chunks": 3,
            "processed_relpaths": {"court=33_10/bench=hc_cis_mas/B_all_chunks.json"},
        })
        pipeline._run_es_pipeline = MagicMock(return_value={
            "es_uploaded": 1,
            "es_errors": 0,
            "skipped_es": 0,
        })

        year = 2025
        app_inv_path = "app/High_Court_Judgements/year=2025/_inventory.json"
        proc_inv_path = "processed/High_Court_Judgements/year=2025/_inventory.json"
        es_inv_path = "processed/High_Court_Judgements/year=2025/_inventory_es.json"

        inventories = {
            app_inv_path: {"court=33_10/bench=hc_cis_mas/B.json"},
            proc_inv_path: set(),
            es_inv_path: set(),
        }
        pipeline.fetcher.read_json_file.side_effect = lambda path: {"files": sorted(inventories.get(path, set()))}

        stats = pipeline.process_year(year)

        es_delta = pipeline._run_es_pipeline.call_args.args[1]
        self.assertEqual(es_delta, {"court=33_10/bench=hc_cis_mas/B_all_chunks.json"})
        self.assertEqual(stats["processed"], 1)
        self.assertEqual(stats["es_uploaded"], 1)

    def test_hc_scan_saves_app_inventory(self):
        pipeline = JudgmentPipeline.__new__(JudgmentPipeline)
        pipeline.collection = "hc"
        pipeline.no_resume = False
        pipeline.stage = "embed"
        pipeline.es_index = "hc_judgements"
        pipeline.doc_type_config = {}
        pipeline.processed_root = "processed/High_Court_Judgements"
        pipeline.schema_path = "schemas/hc.json"
        pipeline.fetcher = MagicMock()
        pipeline.uploader = MagicMock()
        pipeline._scan_app_files = MagicMock(return_value={"court=33_10/bench=hc_cis_mas/A.json"})
        pipeline._run_es_pipeline = MagicMock(return_value={"es_uploaded": 0, "es_errors": 0, "skipped_es": 0})

        def _read_json(path):
            if path.endswith("app/High_Court_Judgements/year=2025/_inventory.json"):
                raise ValueError("bad json")
            return {"files": []}

        pipeline.fetcher.read_json_file.side_effect = _read_json

        pipeline.process_year(2025)

        self.assertTrue(pipeline.uploader.file_system_client.get_file_client.called)


if __name__ == "__main__":
    unittest.main()
