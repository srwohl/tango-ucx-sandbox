"""Decodes the opaque frames of sources/eiger_stream into images. Several can share the work as pullers.

The optional property `roi` ("top,left,side") keeps only that square, so that large frames do not travel
further than this device. With memory = "cuda:0" the compressed frames arrive in GPU memory and are
decoded there (bslz4_gpu.py); the images are published from GPU memory.

An indexed frame (codec 2) has after its bslz4 bytes, at `table_at`, the table of where its blocks are,
which the GPU decoder reads instead of walking the blocks. The CPU decoder needs no table.
"""

import struct

import bitshuffle
import numpy as np

import device
from bslz4_index import end_of

DTYPES = {8: np.dtype("u1"), 16: np.dtype("<u2"), 32: np.dtype("<u4")}
block_sizes = {}  # by series: the block size of its first indexed frame, read once from GPU memory


def decode(data, fields):
    shape, dtype = (int(fields["height"]), int(fields["width"])), DTYPES[int(fields["bits"])]
    if not fields["codec"]:
        return data.view(dtype).reshape(shape)
    table_at = int(fields["table_at"]) if fields["codec"] == 2 else None
    if device.array_module(data) is not np:
        import bslz4_gpu

        if table_at is None:
            return bslz4_gpu.decode(data, shape, dtype)
        series = int(fields["series"])
        if series not in block_sizes:
            block_sizes[series] = int.from_bytes(data[8:12].get().tobytes(), "big")
        table = data[table_at:].view(np.uint32)
        return bslz4_gpu.decode(data[:table_at], shape, dtype, block_sizes[series], table)
    if table_at is not None:
        data = data[:end_of(data, table_at, shape[0] * shape[1], dtype.itemsize)]
    # The HDF5 bitshuffle chunk: total bytes and block bytes, big-endian, then the LZ4 blocks.
    _, block_bytes = struct.unpack(">QI", data[:12].tobytes())
    return bitshuffle.decompress_lz4(data[12:], shape, dtype, block_bytes // dtype.itemsize)


def series(pipe):
    roi = pipe.option("roi", "")
    top, left, side = (int(n) for n in roi.split(",")) if roi else (0, 0, None)
    turns, first, last = 0, None, None  # as a puller: its turns, and the frames of the last one
    for data, fields in pipe.frames(pipe.property("upstream")):
        image = decode(data, fields)
        if side:
            image = image[top:top + side, left:left + side]
        pipe.publish(image, fields)
        index = int(fields["index"])
        if last is None or index != last + 1:
            turns, first = turns + 1, index
        last = index
        device.show(f"{turns} turns, last {first}-{last}")


device.serve(series, "Bslz4Decode")
