"""Where each block of a bslz4 image starts, found on the CPU, so that a GPU decoder need not walk them.

bslz4 is a 12-byte header and then blocks, each a 4-byte big-endian length and its LZ4 data: where a
block starts follows from the length of the one before. A CPU walks that chain where the image arrives,
in its cache; one GPU thread walking it through GPU memory takes milliseconds for a large image.

Needs only numpy, so that a device on a host without a GPU can make the table.
"""

import struct

import numpy as np

_length = struct.Struct(">I").unpack_from


def blocks_of(elements, itemsize, block_bytes=8192):
    """The blocks of an image of `elements` elements: whole ones, and a last one of what remains,
    rounded down to a multiple of 8 elements, when that is not nothing."""
    block = block_bytes // itemsize
    full, remainder = divmod(elements, block)
    return full + (remainder - remainder % 8 > 0)


def block_table(data, elements, itemsize, block_bytes=8192):
    """Where each block's 4-byte length is, counted from the start of the bslz4 bytes `data`: a uint32
    array, one entry a block."""
    view = memoryview(data)
    starts = []
    at = 12
    for _ in range(blocks_of(elements, itemsize, block_bytes)):
        starts.append(at)
        at += 4 + _length(view, at)[0]
    return np.array(starts, np.uint32)


def end_of(frame, table_at, elements, itemsize):
    """Where the bslz4 bytes of an indexed frame end, without the padding before its table at `table_at`:
    after the last block and the raw elements that follow it. The bitshuffle library takes no more."""
    view = memoryview(frame).cast("B")
    table = np.frombuffer(view[table_at:], "<u4")
    at = int(table[-1]) + 4 + _length(view, int(table[-1]))[0] if len(table) else 12
    return at + elements % (_length(view, 8)[0] // itemsize) % 8 * itemsize
