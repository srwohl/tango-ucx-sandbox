"""Attaches the sample position of each frame, by its frame number.

The positions come from a PandA, the Tango device in the property `panda`, whose PositionTable has a row
of frame number, x and y in micrometres for each exposure, as sources/panda_replay serves it. Or from a
CSV file in the property `positions`, of x,y rows, one per frame number, which may appear after the device
starts, as the detector simulator writes it. Frames without a position are not published, and counted.
"""

from pathlib import Path

import numpy as np
import tango

import device


def positions(pipe):
    """Frame number to (x, y) in micrometres."""
    panda = pipe.option("panda", "")
    if panda:
        try:
            table = tango.DeviceProxy(panda).PositionTable
        except tango.DevFailed as error:
            raise device.Waiting(f"cannot read the positions of {panda}: {error.args[0].desc}") from error
        return {int(frame): (x, y) for frame, x, y in table if np.isfinite(x) and np.isfinite(y)}
    path = Path(pipe.property("positions"))
    if not path.exists():
        raise device.Waiting(f"no sample positions in {path} yet")
    return dict(enumerate(map(tuple, np.loadtxt(path, delimiter=","))))


def series(pipe):
    placed = positions(pipe)
    unplaced = 0
    for image, fields in pipe.frames(pipe.property("upstream")):
        frame = int(fields["frame"])
        if frame not in placed:
            unplaced += 1
            continue
        x, y = placed[frame]
        pipe.publish(image, {**fields, "x": float(x), "y": float(y)})
    if unplaced:
        print(f"positions: {unplaced} frames without a position", flush=True)


device.serve(series, "Positions")
