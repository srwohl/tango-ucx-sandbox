"""Attaches the sample position of each frame, from a CSV file of x,y rows, one per frame number.

The file may appear after the device starts, as the detector simulator writes it. Frames without a row
are not published, and counted.
"""

from pathlib import Path

import numpy as np

import device


def series(pipe):
    path = Path(pipe.property("positions"))
    if not path.exists():
        raise device.Waiting(f"no sample positions in {path} yet")
    positions = np.loadtxt(path, delimiter=",")
    unplaced = 0
    for image, fields in pipe.frames(pipe.property("upstream")):
        frame = int(fields["frame"])
        if frame >= len(positions):
            unplaced += 1
            continue
        x, y = positions[frame]
        pipe.publish(image, {**fields, "x": x, "y": y})
    if unplaced:
        print(f"positions: {unplaced} frames without a position", flush=True)


device.serve(series, "Positions")
