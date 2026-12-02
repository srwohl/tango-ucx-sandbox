"""The EIGER simulator, as an EIGER2 that streams DECTRIS Stream V2.

It is not a Tango device. A control system talks to it over its REST interface, as to a real detector.
Without --dataset it sends synthetic frames of --size. With --dataset it replays recorded scans from --data
(blocks/datasets.py):

    nanomax  the NanoMAX scan of a Siemens star, as an EIGER2 X 4M. Its sample positions go to
             positions.csv in --out.
    cu2o     the PETRA III scans of Cu2O nanocubes, as an EIGER2 512: one recorded scan per series, one
             after another, and from the first again.
"""

import argparse
import asyncio
import threading
from pathlib import Path

import h5py
import numpy as np
from eigersim import config, server, stream_v2
from eigersim.dataset import compress

from blocks.datasets import DATASETS, scan_path

INVALID = 2**32 - 1
BLOCK = 53  # frames. The Cu2O files are chunked by this many: reading single frames decompresses them all.

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--http", required=True, help="host:port of the REST interface")
parser.add_argument("--stream", required=True, help="where to bind Stream V2, as tcp://host:port")
parser.add_argument("--dataset", choices=DATASETS, help="recorded scans to replay; synthetic frames without")
parser.add_argument("--data", type=Path, help="folder of the dataset")
parser.add_argument("--out", type=Path, help="where positions.csv and master.h5 go")
parser.add_argument("--size", default="512x512", help="width x height of synthetic frames")
args = parser.parse_args()
DATASET = DATASETS[args.dataset] if args.dataset else None
DATA = args.data.resolve() if args.data else None


def scan_frames(number, shape):
    """The frames of one recorded Cu2O scan, compressed as the detector sends them."""
    frames = []
    with h5py.File(scan_path(DATA, number)) as file:
        images, bad = file["measured/diffraction_patterns"], file["measured/mask"][:] == 0
        for begin in range(0, len(images), BLOCK):
            block = images[begin:begin + BLOCK].astype(np.uint32)
            block[:, bad] = INVALID
            frames += [stream_v2.image_data({"threshold_1": compress(image, "bslz4", "cbor")}, shape, 32, "bslz4")
                       for image in block]
    return frames


class Playlist(server.Detector):
    """Replays the recorded scans of a dataset one after another, one per series, and then from the start."""

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        self.lock = threading.Lock()
        self.ready = {}  # scan number -> frames. Holds the current one and the next.

    def scan_of(self, series):
        return DATASET.scans[(series - 1) % len(DATASET.scans)]

    def load(self, number):
        with self.lock:
            if number not in self.ready:
                self.ready[number] = scan_frames(number, self.shape)
            return self.ready[number]

    def _build_dataset(self):
        self.frames = self.load(self.scan_of(self.series + 1))
        self.config["bit_depth_image"]["value"] = 32
        self.loaded_format = self.replay_format

    async def arm(self):
        number, following = self.scan_of(self.series + 1), self.scan_of(self.series + 2)
        self.frames = await asyncio.get_running_loop().run_in_executor(None, self.load, number)
        for old in set(self.ready) - {number, following}:
            del self.ready[old]
        series = await super().arm()
        print(f"series {series} replays scan {number}", flush=True)
        threading.Thread(target=self.load, args=(following,), daemon=True).start()
        return series


host, port = args.http.rsplit(":", 1)
# The simulator has no detector of these sizes. Its EIGER2 profile takes the size of one.
options = ["--model", "eiger2-16m", "--host", host, "--port", port, "--zmq-v2", args.stream,
           "--zmq", f"tcp://{host}:*"]  # Stream V1, which is not used
if DATASET:
    config.DETECTOR_MODELS["eiger2-16m"] = (*DATASET.detector, "1.8.0")
    if DATASET.scans:
        server.Detector = Playlist
    else:
        with h5py.File(DATA / "000063.h5") as scan:
            motors = scan["entry/measurement/pseudo"]
            positions = np.column_stack([motors["x"], motors["y"]])
        with h5py.File(args.out / "master.h5", "w") as master:
            link = h5py.ExternalLink(str(DATA / "scan_000063_eiger4m.h5"), "/entry/instrument/Eiger/data")
            master.create_group("entry/data")["data_000001"] = link
        # Last, so that a device that waits for the file finds it complete.
        np.savetxt(args.out / "positions.new", positions, delimiter=",", fmt="%.6f")
        (args.out / "positions.new").replace(args.out / "positions.csv")
        options += ["--dataset", str(args.out / "master.h5")]
else:
    width, height = (int(n) for n in args.size.split("x"))
    config.DETECTOR_MODELS["eiger2-16m"] = ("Dectris Eiger2 (simulated)", width, height, "1.8.0")
server.main(options)
