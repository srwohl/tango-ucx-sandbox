"""The eiger-hdf5 recipe: two writers share the images; the master file has every one, pixel for pixel. Indexed
frames are written without their table of blocks."""

import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

import bitshuffle.h5  # noqa: F401  the filter, to read the images back
import h5py
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
FRAMES = 100


@pytest.mark.parametrize("indexed", ["true", "false"])
def test_two_writers_write_every_image_once(indexed):
    process = subprocess.Popen([sys.executable, ROOT / "run.py", "eiger-hdf5", "--port", "0",
                                "--set", f"scan.frames={FRAMES}", "--set", f"front.indexed={indexed}"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    limit = threading.Timer(60, process.terminate)
    limit.start()
    seen, written = [], []
    try:
        for line in process.stdout:
            seen.append(line)
            if match := re.match(r"write_hdf5: (\d+) images in (\S+)", line):
                written.append(match)
                if len(written) == 2:
                    break
    finally:
        limit.cancel()
        process.send_signal(signal.SIGTERM)
        process.wait(30)
    assert len(written) == 2, "".join(seen)
    assert sum(int(match[1]) for match in written) == FRAMES
    directory = Path(written[0][2]).parent
    report = subprocess.check_output([sys.executable, ROOT / "tools/hdf5_master.py", directory, "eiger", "1"], text=True)
    assert f"{FRAMES} frames from 2 files, 0 missing" in report
    with h5py.File(directory / "master.h5") as master:
        images = master["entry/data/data"][:]
    # The simulator's synthetic image n is 3 * row + column + n % 4.
    row, column = np.indices(images.shape[1:])
    expected = (3 * row + column)[None] + (np.arange(FRAMES) % 4)[:, None, None]
    assert np.array_equal(images, expected.astype(np.uint16))
