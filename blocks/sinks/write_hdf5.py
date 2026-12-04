"""Writes the compressed images of sources/eiger_stream to HDF5, as they came: one chunk each.

A bslz4 image is the chunk format of HDF5's bitshuffle filter, so it is written with write_direct_chunk,
without decoding it. Each device writes its own file per series, <directory>/<prefix>_<series>_<device>.h5,
and several can share the work as pullers. Each file records in /entry/data/frame which detector image
each of its rows is. tools/hdf5_master.py joins the files of a series into one virtual dataset.

Of an indexed frame (codec 2) only the bslz4 bytes are written, without the table after them, so that each
chunk is as the bitshuffle filter writes it.
"""

from pathlib import Path

import bitshuffle.h5
import h5py

import device
from blocks.transforms.bslz4_index import end_of

DTYPES = {8: "u1", 16: "<u2", 32: "<u4"}


def series(pipe):
    directory, prefix = Path(pipe.property("directory")), pipe.property("prefix")
    directory.mkdir(parents=True, exist_ok=True)
    me = pipe.name.split("/")[-1]
    file, turns, first, last = None, 0, None, None  # as a puller: its turns, and the frames of the last one
    try:
        for data, fields in pipe.frames(pipe.property("upstream")):
            if file is None:
                height, width, bits = int(fields["height"]), int(fields["width"]), int(fields["bits"])
                file = h5py.File(directory / f"{prefix}_{int(fields['series']):05d}_{me}.h5", "w")
                group = file.create_group("entry/data")
                filter = {} if not fields["codec"] else dict(
                    compression=bitshuffle.h5.H5FILTER, compression_opts=(0, bitshuffle.h5.H5_COMPRESS_LZ4))
                images = group.create_dataset("data", (0, height, width), DTYPES[bits], chunks=(1, height, width),
                                              maxshape=(None, height, width), **filter)
                frames = group.create_dataset("frame", (0,), "<u8", maxshape=(None,))
            row = len(frames)
            images.resize(row + 1, axis=0)
            frames.resize(row + 1, axis=0)
            if fields["codec"] == 2:
                data = data[:end_of(data, int(fields["table_at"]), height * width, bits // 8)]
            images.id.write_direct_chunk((row, 0, 0), data.tobytes())
            frames[row] = int(fields["frame"])
            index = int(fields["index"])
            if last is None or index != last + 1:
                turns, first = turns + 1, index
            last = index
            device.show(f"{row + 1} images in {Path(file.filename).name}, {turns} turns, last {first}-{last}")
    finally:
        if file is not None:
            print(f"write_hdf5: {len(file['entry/data/frame'])} images in {file.filename}", flush=True)
            file.close()


device.serve(series, "WriteHdf5")
