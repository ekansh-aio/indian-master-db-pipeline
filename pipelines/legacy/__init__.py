"""
DEPRECATED: the S3 batch upload pipeline, kept for reference only.

Judgments now come from the eCourts scraper (pipelines/scrape/) followed by
Stage B (pipelines/process/). The scripts here refuse to run.
"""

import sys


def refuse_to_run(script: str) -> None:
    sys.exit(f"""{script} is deprecated and kept for reference only.
Use the scraper:  python pipelines/scrape/hc/run.py --help
then Stage B:     python pipelines/process/hc.py --help""")
