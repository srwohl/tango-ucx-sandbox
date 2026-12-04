"""The pull recipe: opaque frames shared by three pullers. Together they receive each frame once."""

import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).parent.parent


def frames(text):
    """"0-3,12" as [0, 1, 2, 3, 12]."""
    numbers = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        numbers += range(int(first), int(last or first) + 1)
    return numbers


def test_pullers_share_every_frame_once():
    check_shares()


def check_shares(*options):
    """Runs the pull recipe with 60 frames, and checks that the pullers' shares add up to them all."""
    process = subprocess.Popen([sys.executable, ROOT / "run.py", "pull", "--port", "0", "--set", "source.frames=60",
                                *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(60, process.terminate)
    limit.start()
    reports, seen = [], []
    try:
        for line in process.stdout:
            seen.append(line)
            # The pullers' reports of the first series. Another's of the next can come before the last of
            # them, as each puller ends a series in its own time.
            if match := re.match(r"check: series 1, (\d+) frames, (\d+) wrong, frames (\S+)", line):
                reports.append(match)
                if len(reports) == 3:
                    break
    finally:
        limit.cancel()
        process.send_signal(signal.SIGTERM)
        process.wait(30)
    assert len(reports) == 3, "".join(seen)
    assert all(int(report[2]) == 0 for report in reports)
    received = sorted(n for report in reports for n in frames(report[3]))
    assert received == list(range(60))
    assert all(int(report[1]) > 0 for report in reports), "a puller had no share"
