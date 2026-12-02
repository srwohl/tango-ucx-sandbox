"""One scan of the ptycho recipe. Needs the cuda environment, a GPU and the NanoMAX data."""

import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
DATA = ROOT.parent / "testdata/nanomax-ptycho-eiger2x4m"

cupy = pytest.importorskip("cupy")
try:
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    pytest.skip("no GPU", allow_module_level=True)
if not DATA.exists():
    pytest.skip(f"no data in {DATA}", allow_module_level=True)


def find(process, pattern):
    seen = []
    for line in process.stdout:
        seen.append(line)
        if match := re.search(pattern, line):
            return match
    pytest.fail("".join(seen))


def test_a_scan_is_reconstructed():
    process = subprocess.Popen([sys.executable, ROOT / "run.py", "ptycho", "--port", "0", "--set", "scan.period=0.05"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(120, process.terminate)
    limit.start()
    try:
        assert find(process, r"^(\d+ images)(, \d+/s)(.*)").group(1, 3) == ("169 images", "")
        assert float(find(process, r"error ([\d.]+)")[1]) < 0.005
    finally:
        limit.cancel()
        process.send_signal(signal.SIGTERM)
        process.wait(30)
