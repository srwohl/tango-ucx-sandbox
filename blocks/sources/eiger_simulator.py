"""The EIGER simulator, as an EIGER2 that streams DECTRIS Stream V2.

It is not a Tango device. A control system talks to it over its REST interface, as to a real detector.
Without --data it sends synthetic frames of --size. With --data it replays the NanoMAX scan in that folder,
as an EIGER2 X 4M, and writes the sample positions to positions.csv in --out.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from eigersim import config, server

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--http", required=True, help="host:port of the REST interface")
parser.add_argument("--stream", required=True, help="where to bind Stream V2, as tcp://host:port")
parser.add_argument("--data", type=Path, help="folder of the NanoMAX scan")
parser.add_argument("--out", type=Path, help="where positions.csv and master.h5 go")
parser.add_argument("--size", default="512x512", help="width x height of synthetic frames")
args = parser.parse_args()

host, port = args.http.rsplit(":", 1)
# The simulator has no detector of these sizes. Its EIGER2 profile takes the size of one.
options = ["--model", "eiger2-16m", "--host", host, "--port", port, "--zmq-v2", args.stream,
           "--zmq", f"tcp://{host}:*"]  # Stream V1, which is not used
if args.data:
    data = args.data.resolve()
    config.DETECTOR_MODELS["eiger2-16m"] = ("Dectris Eiger2 X 4M", 2068, 2162, "1.8.0")
    with h5py.File(data / "000063.h5") as scan:
        motors = scan["entry/measurement/pseudo"]
        positions = np.column_stack([motors["x"], motors["y"]])
    with h5py.File(args.out / "master.h5", "w") as master:
        link = h5py.ExternalLink(str(data / "scan_000063_eiger4m.h5"), "/entry/instrument/Eiger/data")
        master.create_group("entry/data")["data_000001"] = link
    # Last, so that a device that waits for the file finds it complete.
    np.savetxt(args.out / "positions.new", positions, delimiter=",", fmt="%.6f")
    (args.out / "positions.new").replace(args.out / "positions.csv")
    options += ["--dataset", str(args.out / "master.h5")]
else:
    width, height = (int(n) for n in args.size.split("x"))
    config.DETECTOR_MODELS["eiger2-16m"] = ("Dectris Eiger2 (simulated)", width, height, "1.8.0")
server.main(options)
