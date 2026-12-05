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
import hashlib
import json
import logging
import math
import subprocess
import tempfile
import threading
from pathlib import Path

import h5py
import numpy as np
import zmq
from fastapi import Body, HTTPException
from eigersim import config, server, stream_v2
from blocks.sources.frame_source import Cu2OFrameSource, DatasetFrameSource
from blocks.sources.ptycho import PtychoFrameSource
from blocks.sources.ptycho_stats import chunk_stats, summarize_stats

from blocks.datasets import DATASETS, NANOMAX

log = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--http", required=True, help="host:port of the REST interface")
parser.add_argument("--stream", required=True, help="where to bind Stream V2, as tcp://host:port")
parser.add_argument("--dataset", choices=DATASETS, help="recorded scans to replay; synthetic frames without")
parser.add_argument("--data", type=Path, help="folder of the dataset")
parser.add_argument("--out", type=Path, help="where positions.csv and master.h5 go")
parser.add_argument("--size", default="512x512", help="width x height of synthetic frames")
parser.add_argument("--ptycho-control", type=str.lower, default="false", choices=("true", "false"),
                    help="expose Tango-controlled ptychography source settings")
args = parser.parse_args()
PTYCHO_CONTROL = args.ptycho_control == "true"
if PTYCHO_CONTROL and args.dataset:
    parser.error("--ptycho-control cannot be combined with --dataset")
DATASET = DATASETS[args.dataset] if args.dataset else None
DATA = args.data.resolve() if args.data else None


def detector_frame(frame, compression, stream_format):
    if stream_format == "cbor":
        return stream_v2.image_data(frame.payloads, frame.shape, frame.bits, compression)
    payload = frame.payloads["threshold_1"]
    encoding = "lz4<" if compression == "lz4" else f"bs{frame.bits}-lz4<"
    description = dict(htype="dimage_d-1.0", encoding=encoding,
                       shape=frame.shape[::-1], type=f"uint{frame.bits}", size=len(payload))
    return (zmq.Frame(payload), json.dumps(description).encode(), hashlib.md5(payload).hexdigest())


class SourceDetector(server.Detector):
    """Use a FrameSource for the simulator's recorded and built-in frame pools."""

    def frame_source(self):
        return DatasetFrameSource(self.dataset, self.shape, self.bit_depths)

    def _build_dataset(self):
        total_size, frames = 0, []
        compression, stream_format, channels = self.replay_format
        for frame in self.frame_source().frames(compression, stream_format, channels):
            size = sum(map(len, frame.payloads.values()))
            if total_size + size > self.max_memory:
                if not frames:
                    raise ValueError(f"First compressed frame needs {size} bytes, "
                                     f"but --max-memory is {self.max_memory}")
                break
            frames.append(detector_frame(frame, compression, stream_format))
            total_size += size
        if not frames:
            raise ValueError(f"No {compression} image frames found in {self.dataset}")
        log.info("Loaded %d frames in %.1f MB", len(frames), total_size * 1e-6)
        self.frames = frames
        self.config["bit_depth_image"]["value"] = frame.bits
        self.loaded_format = self.replay_format


class Playlist(SourceDetector):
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
                source = Cu2OFrameSource(DATA, number, self.shape)
                self.ready[number] = [detector_frame(frame, "bslz4", "cbor") for frame in source.frames()]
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


def initial_ptycho_settings():
    return {"photons": 1e8, "positions": 1000, "step": 0.3, "defocus": NANOMAX.geometry.defocus,
            "object": "siemens", "seed": 0, "size": args.size, "bits": 16}


PTYCHO_KEYS = set(initial_ptycho_settings())
_ptycho_lock = threading.RLock()
_ptycho_state = {"pending": initial_ptycho_settings(), "effective": None,
                 "stats": {"median_bytes": 0, "max_bytes": 0, "ratio": 0, "band_share": 0},
                 "error": "", "generating": False}


def validate_ptycho_updates(updates):
    if not isinstance(updates, dict) or not updates or updates.keys() - PTYCHO_KEYS:
        raise HTTPException(400, f"settings must contain one or more of {sorted(PTYCHO_KEYS)}")
    try:
        merged = dict(_ptycho_state["pending"])
        merged.update(updates)
        merged["photons"] = float(merged["photons"])
        merged["positions"] = int(merged["positions"])
        merged["step"] = float(merged["step"])
        merged["defocus"] = float(merged["defocus"])
        merged["object"] = str(merged["object"])
        merged["seed"] = int(merged["seed"])
        merged["size"] = str(merged["size"])
        merged["bits"] = int(merged["bits"])
        if not math.isfinite(merged["photons"]) or merged["photons"] < 0:
            raise ValueError("photons must be a finite non-negative number")
        if merged["positions"] < 1:
            raise ValueError("positions must be positive")
        if merged["seed"] < 0:
            raise ValueError("seed must be non-negative")
        if not math.isfinite(merged["step"]) or merged["step"] <= 0:
            raise ValueError("step must be a finite positive number")
        if not math.isfinite(merged["defocus"]):
            raise ValueError("defocus must be finite")
        if merged["bits"] not in (8, 16, 32):
            raise ValueError("bits must be 8, 16, or 32")
        if not merged["object"]:
            raise ValueError("object must be siemens or an image path")
        dimensions = merged["size"].lower().split("x")
        if len(dimensions) != 2:
            raise ValueError("size must be WIDTHxHEIGHT")
        width, height = (int(value) for value in dimensions)
        if width < 1 or height < 1:
            raise ValueError("size dimensions must be positive")
    except (TypeError, ValueError, OverflowError) as error:
        raise HTTPException(400, str(error)) from error
    return merged


class PtychoPlaylist(SourceDetector):
    """Generate and replay a bounded ptychography pool when pending settings change."""

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        self.frames = []
        self.arm_lock = asyncio.Lock()
        self.loaded_format = self.replay_format

    def _load_dataset(self):
        # Initialize detector configuration now; the first pool is generated when the first arm arrives.
        with _ptycho_lock:
            bits = _ptycho_state["pending"]["bits"]
        self.config["bit_depth_image"]["value"] = bits
        self.loaded_format = self.replay_format

    def validate_arm(self, expected_format=None):
        if self.zmq is None:
            raise HTTPException(409, "Initialize before arming")
        replay_format = self.replay_format
        if replay_format != ("bslz4", "cbor", ("threshold_1",)):
            raise HTTPException(400, "ptycho source requires bslz4 compression and single-channel CBOR")
        if expected_format is not None and replay_format != expected_format:
            raise HTTPException(409, "detector stream settings changed during ptychography generation")
        if (self.config["trigger_mode"]["value"] != "ints"
                or self.config["ntrigger"]["value"] != 1):
            raise HTTPException(400, "the simulated detector supports a single internal trigger")
        return replay_format

    async def initialize(self):
        async with self.arm_lock:
            return await super().initialize()

    async def arm(self):
        async with self.arm_lock:
            if self.armed:
                raise HTTPException(409, "Disarm before generating ptychography frames")
            replay_format = self.validate_arm()
            with _ptycho_lock:
                settings = dict(_ptycho_state["pending"])
                needs_pool = settings != _ptycho_state["effective"]
                if needs_pool:
                    _ptycho_state["generating"] = True
            replacement = None
            if needs_pool:
                try:
                    replacement = await asyncio.to_thread(self.generate_pool, settings, replay_format)
                except Exception as error:
                    with _ptycho_lock:
                        _ptycho_state.update(error=str(error), generating=False)
                    raise HTTPException(500, f"ptychography pool generation failed: {error}") from error
                pool, shape, bits, stats = replacement
                old = (self.frames, self.shape, self.config["x_pixels_in_detector"]["value"],
                       self.config["y_pixels_in_detector"]["value"], self.config["bit_depth_image"]["value"],
                       self.loaded_format)
                self.frames, self.shape = pool, shape
                self.config["x_pixels_in_detector"]["value"] = shape[1]
                self.config["y_pixels_in_detector"]["value"] = shape[0]
                self.config["bit_depth_image"]["value"] = bits
                self.loaded_format = replay_format
            try:
                self.validate_arm(replay_format)
                series = await super().arm()
            except Exception as error:
                if replacement is not None:
                    self.frames, self.shape = old[:2]
                    self.config["x_pixels_in_detector"]["value"] = old[2]
                    self.config["y_pixels_in_detector"]["value"] = old[3]
                    self.config["bit_depth_image"]["value"] = old[4]
                    self.loaded_format = old[5]
                with _ptycho_lock:
                    _ptycho_state.update(error=str(error), generating=False)
                raise
            if replacement is not None:
                with _ptycho_lock:
                    _ptycho_state.update(effective=settings, stats=stats, error="", generating=False)
            else:
                with _ptycho_lock:
                    _ptycho_state["error"] = ""
            return series

    async def disarm(self):
        async with self.arm_lock:
            return await super().disarm()

    def generate_pool(self, settings, replay_format):
        width, height = (int(value) for value in settings["size"].lower().split("x"))
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="eiger-ptycho-") as temporary:
            output = Path(temporary) / "frames.h5"
            command = ["pixi", "run", "-e", "sim", "python", "-m", "blocks.ptycho_sim",
                       "--out", str(output), "--size", settings["size"], "--bits", str(settings["bits"]),
                       "--photons", str(settings["photons"]), "--positions", str(settings["positions"]),
                       "--step", str(settings["step"]), "--defocus", str(settings["defocus"]),
                       "--object", settings["object"], "--seed", str(settings["seed"])]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=24 * 60 * 60)
            if result.returncode:
                detail = result.stderr.strip() or result.stdout.strip()
                raise RuntimeError(f"generator exited {result.returncode}: {detail}")
            if not output.is_file():
                raise RuntimeError("generator completed without writing its HDF5 output")
            try:
                generator_stats = json.loads(result.stdout.strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError) as error:
                raise RuntimeError("generator did not finish with its JSON summary") from error
            if generator_stats.get("frames") != settings["positions"]:
                raise RuntimeError(f"generator wrote {generator_stats.get('frames')} frames for "
                                   f"{settings['positions']} positions")
            compression, stream_format, channels = replay_format
            pool, total_size = [], 0
            sizes, shares = [], []
            for frame in PtychoFrameSource(output).frames(compression, stream_format, channels):
                if frame.shape != (height, width) or frame.bits != settings["bits"]:
                    raise ValueError(f"generator returned {frame.shape} at {frame.bits} bits; expected "
                                     f"{(height, width)} at {settings['bits']} bits")
                size = sum(map(len, frame.payloads.values()))
                if total_size + size > self.max_memory:
                    if not pool:
                        raise ValueError(f"First compressed frame needs {size} bytes, but --max-memory is "
                                         f"{self.max_memory}")
                    break
                length, band = chunk_stats(frame.payloads["threshold_1"], frame.shape, frame.bits,
                                           (1925, 1818, 512))
                pool.append(detector_frame(frame, compression, stream_format))
                total_size += size
                sizes.append(length)
                shares.append(band / length)
            if not pool:
                raise ValueError("the generated file contains no replayable frames")
            stats = summarize_stats(sizes, shares, (height, width), settings["bits"])
            return pool, (height, width), settings["bits"], stats


if PTYCHO_CONTROL:
    def ptycho_state():
        with _ptycho_lock:
            return dict(_ptycho_state)

    def ptycho_settings(body: dict = Body(...)):
        with _ptycho_lock:
            _ptycho_state["pending"] = validate_ptycho_updates(body.get("value"))
            return {"value": _ptycho_state["pending"]}

    server.app.add_api_route("/ptycho/api/1.0.0/state", ptycho_state, methods=["GET"])
    server.app.add_api_route("/ptycho/api/1.0.0/settings", ptycho_settings, methods=["PUT"])


host, port = args.http.rsplit(":", 1)
# The simulator has no detector of these sizes. Its EIGER2 profile takes the size of one.
options = ["--model", "eiger2-16m", "--host", host, "--port", port, "--zmq-v2", args.stream,
           "--zmq", f"tcp://{host}:*"]  # Stream V1, which is not used
server.Detector = SourceDetector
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
if PTYCHO_CONTROL:
    server.Detector = PtychoPlaylist
server.main(options)
