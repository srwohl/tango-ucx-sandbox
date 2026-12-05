"""Statistics for DECTRIS-style, directly-written bslz4 HDF5 chunks.

Run ``python -m blocks.sources.ptycho_stats FILE --roi 1925,1818,512``. The band share counts
whole compressed blocks that overlap the ROI rows, including each block's four-byte length. Its
denominator is each complete chunk, including the 12-byte bslz4 header.
"""

import argparse
import json
import statistics
import struct
from pathlib import Path

import h5py
import numpy as np
from blocks.transforms.bslz4_index import block_table

DATA = "/entry/data/data"
BLOCK_BYTES = 8192


def roi_for(shape, roi):
    """Clip (top, left, side) to a useful square ROI inside `shape`."""
    rows, columns = shape
    top, left, side = roi
    if side <= 0:
        raise ValueError("ROI side must be positive")
    side = min(side, rows, columns)
    top = min(max(top, 0), rows - side)
    left = min(max(left, 0), columns - side)
    return top, left, side


def chunk_stats(chunk, shape, bits, roi):
    """Return this frame's encoded length and compressed bytes belonging to its ROI band."""
    raw = memoryview(chunk).cast("B")
    if len(raw) < 12:
        raise ValueError("a bslz4 chunk is shorter than its 12-byte header")
    top, _, side = roi_for(shape, roi)
    width = shape[1]
    itemsize = bits // 8
    nbytes, block_size = struct.unpack_from(">QI", raw)
    if nbytes != int(np.prod(shape)) * itemsize:
        raise ValueError(f"bslz4 header says {nbytes} bytes for a {shape} {bits}-bit frame")
    if block_size != BLOCK_BYTES:
        raise ValueError(f"expected {BLOCK_BYTES}-byte bslz4 blocks, got {block_size}")
    block_elements = block_size // itemsize
    low, high = top * width, (top + side) * width
    total_elements = shape[0] * width
    band = 0
    compressed_elements = total_elements - total_elements % 8
    for index, at in enumerate(block_table(raw, total_elements, itemsize, block_size)):
        start = index * block_elements
        end_element = min(start + block_elements, compressed_elements)
        end = int(at) + 4 + struct.unpack_from(">I", raw, int(at))[0]
        if start < high and end_element > low:
            band += end - int(at)
    return len(raw), band


def summarize_stats(sizes, shares, shape, bits):
    """Aggregate per-frame compressed lengths and ROI band shares."""
    if not sizes:
        raise ValueError("the ptycho replay pool has no frames")
    median = statistics.median(sizes)
    return {"frames": len(sizes), "median_bytes": median, "max_bytes": max(sizes),
            "ratio": int(np.prod(shape)) * (bits // 8) / median,
            "band_share": statistics.median(shares)}


def stats_from_file(filename, roi=(1925, 1818, 512)):
    """Inspect raw HDF5 chunks and return compressed-frame statistics without decoding them."""
    sizes, shares = [], []
    with h5py.File(filename, "r") as source:
        data = source[DATA]
        if data.ndim != 3 or data.chunks is None:
            raise ValueError(f"{DATA} must be a chunked (frames, rows, columns) dataset")
        if data.chunks[0] != 1:
            raise ValueError("ptycho data must use one HDF5 chunk per frame")
        bits = data.dtype.itemsize * 8
        shape = data.shape[1:]
        for frame in range(data.shape[0]):
            mask, chunk = data.id.read_direct_chunk((frame, 0, 0))
            if mask:
                raise ValueError(f"frame {frame} has an unexpected HDF5 filter mask {mask}")
            length, band = chunk_stats(chunk, shape, bits, roi)
            sizes.append(length)
            shares.append(band / length)
    if not sizes:
        raise ValueError("the ptycho file has no frames")
    return summarize_stats(sizes, shares, shape, bits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--roi", default="1925,1818,512", help="top,left,side")
    args = parser.parse_args()
    roi = tuple(int(value) for value in args.roi.split(","))
    if len(roi) != 3:
        parser.error("--roi must be top,left,side")
    print(json.dumps(stats_from_file(args.file, roi)))


if __name__ == "__main__":
    main()
