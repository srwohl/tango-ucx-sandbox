"""The eiger recipe: a simulated EIGER2, the front device, three decoders as pullers, a merge and a meter."""

import json
import re
import signal
import socket
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_every_image_arrives_decoded_and_in_order():
    check_eiger("eiger")


def test_images_without_a_table_of_blocks_too():
    check_eiger("eiger", "--set", "front.indexed=false")


def check_eiger(recipe, *options):
    """Runs an EIGER recipe for 200 images: the front misses none, and the meter counts all, in order."""
    process = subprocess.Popen([sys.executable, ROOT / "run.py", recipe, "--port", "0", "--set", "scan.frames=200",
                                *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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


def test_a_scan_runs_again_from_the_live_view():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen([sys.executable, ROOT / "run.py", "eiger", "--port", str(port), "--set", "scan.frames=50"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(60, process.terminate)
    limit.start()
    meters, seen = [], []
    try:
        for line in process.stdout:
            seen.append(line)
            if match := re.match(r"meter: (\d+) frames, (\d+) out of order", line):
                meters.append((match[1], match[2]))
                if len(meters) == 1:
                    body = json.dumps({"program": "scan", "options": {"frames": 100, "period": 0.002}}).encode()
                    request = urllib.request.Request(f"http://127.0.0.1:{port}/run", body,
                                                     {"Content-Type": "application/json"}, method="POST")
                    assert urllib.request.urlopen(request, timeout=10).status == 200
                else:
                    break
    finally:
        limit.cancel()
        process.send_signal(signal.SIGTERM)
        process.wait(30)
    assert meters == [("50", "0"), ("100", "0")], "".join(seen)
