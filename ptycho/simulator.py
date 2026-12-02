"""Runs the EIGER simulator as an EIGER2 X 4M that replays the NanoMAX scan.

This runs in the Python environment of the simulator. It writes positions.csv and master.h5 to OUT.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
from eigersim import config, server

data, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
# The simulator has no EIGER2 X 4M. Its EIGER2 profile takes the size of one.
config.DETECTOR_MODELS["eiger2-16m"] = ("Dectris Eiger2 X 4M", 2068, 2162, "1.8.0")
with h5py.File(data / "000063.h5") as scan:
    motors = scan["entry/measurement/pseudo"]
    np.savetxt(out / "positions.csv", np.column_stack([motors["x"], motors["y"]]), delimiter=",", fmt="%.6f")
with h5py.File(out / "master.h5", "w") as master:
    link = h5py.ExternalLink(str(data / "scan_000063_eiger4m.h5"), "/entry/instrument/Eiger/data")
    master.create_group("entry/data")["data_000001"] = link
server.main(["--model", "eiger2-16m", "--dataset", str(out / "master.h5"), *sys.argv[3:]])
