"""
Central Acts Processor — PDF → text → semantic chunks → embeddings → ADLS.

Callable standalone or via run.py:
    python pipelines/scrape/central_acts/process.py [--pdf-dir central_acts_pdfs] [--no-resume] [--no-gpu]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.process_central_acts import main

if __name__ == "__main__":
    main()
