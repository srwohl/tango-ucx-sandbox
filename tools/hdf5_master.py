"""Joins the files that sinks/write_hdf5 wrote for one series into master.h5: one virtual dataset in
detector frame order, /entry/data/data, made of one mapping for each run of consecutive frames of a file.

    python tools/hdf5_master.py DIRECTORY PREFIX SERIES

Frames that no file has read as zeros. The tool prints how many there are.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np


def runs(frames):
    """(first row, first frame, length) of each run of consecutive frames."""
    starts = np.flatnonzero(np.diff(frames, prepend=-2) != 1)
    ends = np.append(starts[1:], len(frames))
    return [(int(a), int(frames[a]), int(b - a)) for a, b in zip(starts, ends)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prefix")
    parser.add_argument("series", type=int)
    args = parser.parse_args()
    parts = sorted(args.directory.glob(f"{args.prefix}_{args.series:05d}_*.h5"))
    if not parts:
        raise SystemExit(f"no files of series {args.series} in {args.directory}")
    mappings, total, written = [], 0, 0
    for path in parts:
        with h5py.File(path) as part:
            images, frames = part["entry/data/data"], part["entry/data/frame"][:]
            shape, dtype = images.shape[1:], images.dtype
            mappings.append((path, len(frames), runs(frames)))
            total = max(total, int(frames.max()) + 1) if len(frames) else total
            written += len(frames)
    layout = h5py.VirtualLayout((total, *shape), dtype)
    for path, rows, file_runs in mappings:
        source = h5py.VirtualSource(path.name, "entry/data/data", (rows, *shape))
        for row, frame, length in file_runs:
            layout[frame:frame + length] = source[row:row + length]
    with h5py.File(args.directory / "master.h5", "w") as master:
        master.create_virtual_dataset("entry/data/data", layout, fillvalue=0)
    print(f"master.h5: {total} frames from {len(parts)} files, {total - written} missing")


if __name__ == "__main__":
    main()
