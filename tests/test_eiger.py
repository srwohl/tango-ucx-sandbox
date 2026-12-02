"""The eiger recipe: a simulated EIGER2, the front device, three decoders as pullers, a merge and a meter."""

import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_every_image_arrives_decoded_and_in_order():
    check_eiger("eiger")


def check_eiger(recipe):
    """Runs an EIGER recipe for 200 images: the front misses none, and the meter counts all, in order."""
    process = subprocess.Popen([sys.executable, ROOT / "run.py", recipe, "--port", "0", "--set", "scan.frames=200"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(60, process.terminate)
    limit.start()
    front = meter = None
    seen = []
    try:
        for line in process.stdout:
            seen.append(line)
            front = front or re.match(r"(\d+) images, \d+/s(, \d+ MISSING)?", line)
            meter = meter or re.match(r"meter: (\d+) frames, (\d+) out of order", line)
            if front and meter:
                break
    finally:
        limit.cancel()
        process.send_signal(signal.SIGTERM)
        process.wait(30)
    assert front and meter, "".join(seen)
    assert front[1] == "200" and front[2] is None
    assert (meter[1], meter[2]) == ("200", "0")
