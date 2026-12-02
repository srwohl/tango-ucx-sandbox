"""A PandA position system, replayed: one recorded sample position per exposure, on a Tango attribute.

It is a plain Tango device, not a tango-ucx one: a control system reads the positions as it would from a
real PandA. transforms/positions attaches them to the frames. The property layout is the dataset, nanomax
or cu2o (blocks/datasets.py), and scan_file the recorded scan to take them from.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
from tango import DevState
from tango.server import Device, attribute, device_property, run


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


class PandaReplay(Device):
    scan_file = device_property(dtype=str, mandatory=True)
    layout = device_property(dtype=str, default_value="nanomax")

    def init_device(self):
        super().init_device()
        load = load_grid if self.layout == "cu2o" else load_positions
        self.positions = load(self.scan_file)
        self.set_state(DevState.ON)

    @attribute(dtype=((float,),), max_dim_x=3, max_dim_y=65536,
               doc="One row per captured exposure with frame ID, x in µm and y in µm.")
    def PositionTable(self):
        return self.positions


if __name__ == "__main__":
    # The server is named after this file, as the launcher registers it.
    run((PandaReplay,), args=[Path(sys.argv[0]).stem, *sys.argv[1:]])
