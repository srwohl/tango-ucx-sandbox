"""Decodes the opaque frames of sources/eiger_stream into images. Several can share the work as pullers.

The optional property `roi` ("top,left,side") keeps only that square, so that large frames do not travel
further than this device. With memory = "cuda:0" the compressed frames arrive in GPU memory and are
decoded there (bslz4_gpu.py); the images are published from GPU memory.
"""

import struct

import bitshuffle
import numpy as np

import device

DTYPES = {8: np.dtype("u1"), 16: np.dtype("<u2"), 32: np.dtype("<u4")}


def decode(data, fields):
    shape, dtype = (int(fields["height"]), int(fields["width"])), DTYPES[int(fields["bits"])]
    if not fields["codec"]:
        return data.view(dtype).reshape(shape)
    if device.array_module(data) is not np:
        import bslz4_gpu

        return bslz4_gpu.decode(data, shape, dtype)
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
