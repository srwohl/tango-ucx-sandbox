"""Two short scans of the ptycho-cu2o recipe. Needs the cuda environment, a GPU and the Cu2O data."""

import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
DATA = ROOT.parent / "testdata/petra3-cu2o-insitu-ptycho"
FRAMES = 300

cupy = pytest.importorskip("cupy")
try:
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    pytest.skip("no GPU", allow_module_level=True)
if not (DATA / "raw").exists():
    pytest.skip(f"no data in {DATA}", allow_module_level=True)


def test_scans_continue_from_each_other_with_positions_from_the_panda():
    process = subprocess.Popen([sys.executable, ROOT / "run.py", "ptycho-cu2o", "--port", "0",
                                "--set", f"scan.frames={FRAMES}", "--set", "scan.period=0.01", "--set", "scan.scans=2"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(150, process.terminate)
    limit.start()
    received, solved, seen = [], [], []
    try:
        for line in process.stdout:
            seen.append(line)
            if match := re.match(r"(\d+) images, \d+/s(.*)", line):
                received.append((int(match[1]), match[2]))
            if match := re.match(r"(\d+) frames, \d+ updates, error ([\d.]+)", line):
                solved.append((int(match[1]), float(match[2])))
                if len(solved) == 2:
                    break
    finally:
        limit.cancel()
        process.send_signal(signal.SIGTERM)
        process.wait(30)
    text = "".join(seen)
    assert received == [(FRAMES, ""), (FRAMES, "")], text
    assert [frames for frames, _ in solved] == [FRAMES, FRAMES], text
    assert "frames skipped" not in text and "without a position" not in text, text
