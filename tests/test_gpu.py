"""The beam-gpu recipe: the same stages in GPU memory lose no frame and find the beam as well."""

import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from test_eiger import check_eiger
from test_pull import check_shares

ROOT = Path(__file__).parent.parent

cupy = pytest.importorskip("cupy")
try:
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    pytest.skip("no GPU", allow_module_level=True)


def test_stages_in_gpu_memory_lose_nothing():
    process = subprocess.Popen([sys.executable, ROOT / "run.py", "beam-gpu", "--port", "0",
                                "--set", "camera.frames=50", "--set", "track.report=25"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(90, process.terminate)
    limit.start()
    found, seen = [], []
    try:
        for line in process.stdout:
            seen.append(line)
            if match := re.match(r"(\d+) frames, (\d+) gaps, beam at .*, RMS error ([\d.]+)", line):
                found.append((int(match[1]), int(match[2]), float(match[3])))
                if len(found) == 4:
                    break
    finally:
        limit.cancel()
        process.send_signal(signal.SIGTERM)
        process.wait(30)
    assert [frames for frames, _, _ in found] == [25, 50, 25, 50], "".join(seen)
    assert all(gaps == 0 and error < 0.1 for _, gaps, error in found)


@pytest.mark.parametrize("source, check", [("cuda:0", "cuda:0"), ("cuda:0", "host"), ("host", "cuda:0")])
def test_opaque_frames_in_gpu_memory(source, check):
    check_shares("--set", f"source.memory={source}", "--set", f"check.memory={check}")


def test_compressed_images_are_decoded_on_the_gpu():
    check_eiger("eiger-gpu")


def test_images_without_a_table_of_blocks_are_decoded_on_the_gpu():
    check_eiger("eiger-gpu", "--set", "front.indexed=false")
