import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).parent


@pytest.fixture
def ptycho():
    process = subprocess.Popen([sys.executable, HERE / "run.py", "--port", "0", "--period", "0.05"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(150, process.terminate)
    limit.start()
    yield process
    limit.cancel()
    process.send_signal(signal.SIGTERM)
    process.wait(30)


def find(process, pattern):
    seen = []
    for line in process.stdout:
        seen.append(line)
        if match := re.search(pattern, line):
            return match
    pytest.fail("".join(seen))


def scan(address, period):
    return subprocess.Popen([sys.executable, HERE / "scan.py", address, "--period", str(period)],
                            stdout=subprocess.DEVNULL)


def test_scans_are_reconstructed_and_lost_images_are_reported(ptycho):
    address = find(ptycho, r"scan.py (\S+)")[1]
    for take in range(3):
        if take:
            scan(address, 0.02).wait(60)
        assert find(ptycho, r"^(\d+ images.*)")[1] == "169 images"
        assert float(find(ptycho, r"error ([\d.]+)")[1]) < 0.005

    eiger = int(subprocess.check_output(["pgrep", "-P", str(ptycho.pid), "-f", "eiger.py"], text=True))
    running = scan(address, 0.02)
    time.sleep(2)
    subprocess.run(["kill", "-STOP", str(eiger)], check=True)
    time.sleep(8)
    subprocess.run(["kill", "-CONT", str(eiger)], check=True)
    assert "MISSING" in find(ptycho, r"^(\d+ images.*)")[1]
    running.wait(60)
