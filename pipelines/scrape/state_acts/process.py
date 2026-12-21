"""
State Acts Processor — PDF → Surya OCR → IndicTrans2 translation → semantic chunks → embeddings → ADLS.

Writes state_acts/app/ and state_acts/processed/, which the ES upload stage reads.

Callable standalone or via run.py:
    python pipelines/scrape/state_acts/process.py --states karnataka,delhi,maharashtra,haryana
    python pipelines/scrape/state_acts/process.py --states maharashtra --no-upload
    python pipelines/scrape/state_acts/process.py --all-states --no-gpu
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.process_state_acts import main

if __name__ == "__main__":
    main()
