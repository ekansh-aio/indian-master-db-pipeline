import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
LOG = Path(r"C:\Users\CL4QR\AppData\Local\Temp\opencode\hc_2025_probe_live.log")


def main() -> int:
    if LOG.exists():
        LOG.unlink()

    with LOG.open("w", encoding="utf-8", buffering=1) as fh:
        proc = subprocess.Popen(
            [sys.executable, "pipelines/process/hc.py", "--years", "2025", "--no-gpu"],
            cwd=ROOT,
            stdout=fh,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        confirmed = False
        reason = "timeout"
        deadline = time.time() + 900

        try:
            while time.time() < deadline and proc.poll() is None:
                time.sleep(10)
                text = LOG.read_text(encoding="utf-8", errors="replace") if LOG.exists() else ""

                if "Torch not compiled with CUDA enabled" in text or "Traceback" in text or "AssertionError" in text:
                    reason = "error_seen"
                    break

                if "Year 2025 (chunk):" in text:
                    confirmed = True
                    reason = "chunk_progress_seen"
                    break

                import re
                m = re.search(r"Year 2025: app=(\d+)\s+proc=(\d+)\s+es=(\d+)\s+delta1=(\d+)\s+delta2=(\d+)", text)
                if m:
                    app, proc_count, es, delta1, delta2 = map(int, m.groups())
                    if delta1 < 5000 and delta1 <= max(1000, (app - proc_count + 1000)):
                        if f"Chunk pipeline: {delta1} docs to process" in text:
                            confirmed = True
                            reason = f"delta1={delta1} delta2={delta2}"
                            break
        finally:
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()

    print(f"confirmed={confirmed} reason={reason} log={LOG}")
    return 0 if confirmed else 1


if __name__ == "__main__":
    raise SystemExit(main())
