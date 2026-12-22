import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.adls_paths import (
    get_app_path,
    get_es_inventory_path,
    get_inventory_path,
    get_processed_path,
)
from core.inventory import compute_deltas, load_inventory
from pipelines.process.hc import JudgmentPipeline


def main() -> int:
    year = 2025
    p = JudgmentPipeline(collection="hc", start_year=year, end_year=year, no_resume=False, gpu=False, stage="embed")

    year_app_path = get_app_path("hc", year)
    app_inv_path = f"{year_app_path}/_inventory.json"
    proc_inv_path = get_inventory_path("hc", year)
    es_inv_path = get_es_inventory_path("hc", year)

    app_files = load_inventory(p.fetcher, app_inv_path) or p._scan_app_files(year)
    proc_files = load_inventory(p.fetcher, proc_inv_path)
    if not proc_files or not any("/" in x for x in proc_files):
        proc_files = p._scan_processed_files(year)
    es_files = load_inventory(p.fetcher, es_inv_path)

    delta1, delta2 = compute_deltas(app_files, proc_files, es_files, "hc", year=year)

    print({
        "app": len(app_files),
        "proc": len(proc_files),
        "es": len(es_files),
        "delta1": len(delta1),
        "delta2": len(delta2),
    })
    print("sample_delta1", list(sorted(delta1))[:5])
    print("sample_delta2", list(sorted(delta2))[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
