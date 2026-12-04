"""A PandA position system, replayed: it captures one recorded sample position per exposure, as a scan runs.

It is a plain Tango device, not a tango-ucx one: a control system arms it and reads the positions as it
would from a real PandA. The property layout is the dataset, nanomax or cu2o (blocks/datasets.py), and
scan_file the recorded scan to take the positions from.

It knows nothing before it is armed. Arm([series, frames, period]) starts a capture for the detector's
series, as the control system does before it triggers the detector: one row of frame number, x and y in
micrometres at the end of each exposure, every `period` seconds, up to `frames` rows or the end of the
recording. As a real PandA sends its captured rows in blocks, the rows become readable in chunks, every
flush_ms, a setting of the live view; and all at the end of the capture. Rows([series, start]) reads them.
transforms/positions attaches them to the frames. A new arm ends the capture before it; the last few
captures can still be read. Its box in the live view shows the positions of the newest capture.
"""

import json
import sys
import threading
import time
from pathlib import Path

import h5py
import numpy as np
from tango import AttrWriteType, DevState
from tango.server import Device, attribute, command, device_property, run

import device

KEPT = 8  # captures that can still be read, for a reader behind by a scan or two
UNKNOWN, CAPTURING, DONE = -1.0, 0.0, 1.0  # the first value of a reply of Rows


def load_positions(path):
    with h5py.File(path) as scan:
        measurement = scan["entry/measurement"]
        counts = measurement["panda2/COUNTER5.OUT_Value"][:]
        x = measurement["pseudo/x"][:]
        y = measurement["pseudo/y"][:]

    frames = counts.astype(np.int64)
    if not len(frames) or not np.array_equal(counts, frames) or np.any(np.diff(frames) <= 0):
        raise ValueError("the replay requires an increasing integer trigger counter")
    return np.column_stack((frames - frames[0], x, y))


def load_grid(path):
    """The positions of a P06 scan. Every scan of the series has the same grid around its middle."""
    with h5py.File(path) as scan:
        positions = scan["measured/positions_mm"][:] * 1e3
    positions -= positions.mean(axis=0)
    return np.column_stack((np.arange(len(positions)), positions))


class Capture:
    """The rows of one armed series: those captured, and those of them that a reader can see."""

    def __init__(self, rows):
        self.rows, self.captured, self.flushed, self.done = rows, 0, 0, False


class PandaReplay(Device):
    scan_file = device_property(dtype=str, mandatory=True)
    layout = device_property(dtype=str, default_value="nanomax")

    def init_device(self):
        super().init_device()
        load = load_grid if self.layout == "cu2o" else load_positions
        self.recording = load(self.scan_file)
        self.lock = threading.Lock()
        self.captures = {}  # series to Capture, the newest last
        self.capturing = None  # the thread of the newest capture
        self.flush = 200.0
        self.set_state(DevState.ON)
        device.show(f"{len(self.recording)} positions recorded, waiting to be armed")

    def delete_device(self):
        self.stop()

    def stop(self):
        with self.lock:
            for capture in self.captures.values():
                capture.done = True
        if self.capturing:
            self.capturing.join()

    @command(dtype_in=(float,), doc_in="series, frames, period: the detector's series, its number of "
             "exposures and the seconds from one to the next")
    def Arm(self, values):
        series, frames, period = int(values[0]), int(values[1]), float(values[2])
        self.stop()
        capture = Capture(self.recording[:frames])
        with self.lock:
            self.captures.pop(series, None)
            self.captures[series] = capture
            while len(self.captures) > KEPT:
                del self.captures[next(iter(self.captures))]
        self.set_state(DevState.RUNNING)
        self.capturing = threading.Thread(target=self.run_capture, args=(series, capture, period), daemon=True)
        self.capturing.start()

    @command(dtype_in=(int,), doc_in="series, start: the detector's series and the first row to read",
             dtype_out=(float,), doc_out="-1 if the series was not armed or is forgotten, 0 while it is "
             "captured, 1 when it is done; then frame, x and y of each row from start on")
    def Rows(self, values):
        series, start = int(values[0]), int(values[1])
        with self.lock:
            capture = self.captures.get(series)
            if capture is None:
                return np.array([UNKNOWN])
            state = DONE if capture.done and capture.flushed == capture.captured else CAPTURING
            return np.concatenate(([state], capture.rows[start:capture.flushed].ravel()))

    def read_flush_ms(self):
        return self.flush

    def write_flush_ms(self, value):
        self.flush = min(max(value, 0.0), 5000.0)

    flush_ms = attribute(dtype=float, access=AttrWriteType.READ_WRITE, fget=read_flush_ms, fset=write_flush_ms,
                         min_value=0, max_value=5000, doc="milliseconds between the chunks of captured rows")

    @attribute(dtype=str, doc="the settings of the live view, as JSON")
    def Settings(self):
        return json.dumps([{"name": "flush_ms", "value": self.flush, "low": 0, "high": 5000,
                            "description": "milliseconds between the chunks of rows the PandA sends"}])

    def run_capture(self, series, capture, period):
        start = flushed = time.monotonic()
        for i, (frame, _, _) in enumerate(capture.rows):
            end = start + (frame + 1) * period  # the row is captured at the end of its exposure
            while not capture.done and time.monotonic() < end:
                time.sleep(min(0.01, max(0.0, end - time.monotonic())))
            with self.lock:
                if capture.done:  # a new arm, or the device stops
                    break
                capture.captured = i + 1
                sent = time.monotonic() >= flushed + self.flush / 1000
                if sent:
                    capture.flushed, flushed = capture.captured, time.monotonic()
            if sent:
                self.show(series, capture)
        with self.lock:
            capture.flushed, capture.done = capture.captured, True
        self.show(series, capture)
        device._show_skipped()  # the box ends on the final count
        self.set_state(DevState.ON)

    @staticmethod
    def show(series, capture):
        """The positions sent so far. Not those to come: a PandA does not know them."""
        rows = capture.rows[:capture.flushed]
        device.show(f"series {series}: {capture.flushed} of {len(capture.rows)} positions sent", rows[:, 1:], dots=True)


if __name__ == "__main__":
    # The server is named after this file, as the launcher registers it.
    run((PandaReplay,), args=[Path(sys.argv[0]).stem, *sys.argv[1:]])
