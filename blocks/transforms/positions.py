"""Attaches the sample position of each frame, by its series and frame number.

The positions come from a PandA, the Tango device in the property `panda`, as sources/panda_replay serves
it: the control system arms it with the detector's series, and it sends rows of frame number, x and y in
micrometres while the scan runs. A frame often comes before its position. The device then holds the frame,
and so the frames behind it upstream, until the position is there. A frame whose position the PandA did not
capture is not published, and counted.

Or the positions come from a CSV file in the property `positions`, of x,y rows, one per frame number, which
may appear after the device starts, as the detector simulator writes it.

Its box in the live view follows the scan: the positions sent so far faint, those of the frames placed
coloured, and the newest marked.
"""

import time
from pathlib import Path

import numpy as np
import tango

import device

POLL = 0.02  # seconds between reads of the PandA while a frame waits for its position
UNARMED = 5  # seconds a series waits for the PandA to be armed with it, before its frames count as unplaced


class Panda:
    """The rows of the PandA's captures, read as they come."""

    def __init__(self, name):
        self.name = name
        try:
            self.proxy = tango.DeviceProxy(name)
            self.proxy.ping()
        except tango.DevFailed as error:
            raise device.Waiting(f"cannot reach {name}: {error.args[0].desc}") from error
        self.series, self.rows, self.state, self.unarmed = None, {}, -1.0, None

    def read(self, series):
        """Reads the rows sent since the last read. Returns False if the PandA was not armed with `series`."""
        if series != self.series:
            self.series, self.rows, self.state = series, {}, -1.0
        try:
            reply = self.proxy.Rows([series, len(self.rows)])
        except tango.DevFailed as error:
            raise device.Waiting(f"cannot read the positions of {self.name}: {error.args[0].desc}") from error
        self.state = reply[0]
        for frame, x, y in reply[1:].reshape(-1, 3):
            self.rows[int(frame)] = (x, y)
        return self.state >= 0

    @property
    def done(self):
        return self.state > 0

    def position(self, pipe, series, frame):
        """The (x, y) of a frame, waiting for the PandA to send it. None if it will not."""
        waited = time.monotonic()
        while frame not in self.rows and not pipe.stopping():
            if self.series == series and self.done or self.unarmed == series:
                return None
            if not self.read(series) and time.monotonic() > waited + UNARMED:
                print(f"positions: {self.name} was not armed with series {series}", flush=True)
                self.unarmed = series
                return None
            if frame not in self.rows:
                time.sleep(POLL)
        return self.rows.get(frame)


def from_file(pipe):
    """Frame number to (x, y) in micrometres."""
    path = Path(pipe.property("positions"))
    if not path.exists():
        raise device.Waiting(f"no sample positions in {path} yet")
    return dict(enumerate(map(tuple, np.loadtxt(path, delimiter=","))))


def series(pipe):
    name = pipe.option("panda", "")
    if name:
        panda = Panda(name)
    else:
        placed = from_file(pipe)
    path, unplaced, shown, number = [], 0, 0, None
    for image, fields in pipe.frames(pipe.property("upstream")):
        number, frame = int(fields.get("series", 0)), int(fields["frame"])
        place = panda.position(pipe, number, frame) if name else placed.get(frame)
        if place is None:
            unplaced += 1
            continue
        x, y = place
        pipe.publish(image, {**fields, "x": float(x), "y": float(y)})
        path.append((x, y))
        if time.monotonic() > shown + 0.2:  # the view shows no more, and a scan has thousands of positions
            shown = time.monotonic()
            show(path, panda.rows.values() if name else placed.values(), number)
    show(path, panda.rows.values() if name else placed.values(), number)
    if unplaced:
        print(f"positions: series {number}: {unplaced} frames without a position", flush=True)


def show(path, sent, number):
    device.show(f"series {number}: {len(path)} frames placed, {len(sent)} positions", path, list(sent), dots=True)


device.serve(series, "Positions")
