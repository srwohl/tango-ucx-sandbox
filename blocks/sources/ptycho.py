"""Read the generator's directly-written bslz4 HDF5 chunks without decoding or recompressing them."""

import struct
from pathlib import Path

import h5py

from blocks.sources.frame_source import Frame

DATA = "/entry/data/data"
BLOCK_BYTES = 8192


class PtychoFrameSource:
    """Yield the generator's EIGER-format compressed frames from one HDF5 file."""

    def __init__(self, filename: str | Path):
        self.filename = filename

    def frames(self, compression="bslz4", stream_format="cbor", channels=("threshold_1",)):
        if compression != "bslz4" or stream_format != "cbor" or channels != ("threshold_1",):
            raise ValueError("ptycho frames require single-channel bslz4 CBOR streaming")
        with h5py.File(self.filename, "r") as source:
            data = source[DATA]
            if data.ndim != 3 or data.chunks is None or data.chunks[0] != 1:
                raise ValueError("ptycho data must have one (height, width) HDF5 chunk per frame")
            bits = data.dtype.itemsize * 8
            for index in range(data.shape[0]):
                mask, body = data.id.read_direct_chunk((index, 0, 0))
                if mask:
                    raise ValueError(f"frame {index} has an unexpected HDF5 filter mask {mask}")
                if len(body) < 12:
                    raise ValueError(f"frame {index} has no bslz4 header")
                nbytes, block_size = struct.unpack_from(">QI", body)
                if nbytes != data.shape[1] * data.shape[2] * data.dtype.itemsize or block_size != BLOCK_BYTES:
                    raise ValueError(f"frame {index} has an invalid bslz4 header")
                yield Frame({"threshold_1": body}, data.shape[1:], bits, BLOCK_BYTES)
