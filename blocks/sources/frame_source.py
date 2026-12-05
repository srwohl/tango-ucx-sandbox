"""Sources of already-compressed EIGER image frames."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Protocol

import h5py
import numpy
from eigersim.dataset import BITSHUFFLE_BLOCK_BYTES, LZ4_BLOCK_BYTES, compress, frames_iter
from blocks.datasets import scan_path

INVALID = 2**32 - 1
CU2O_READ_BLOCK = 53


@dataclass(frozen=True)
class Frame:
    """One compressed image and the metadata needed to put it on the stream."""

    payloads: Mapping[str, bytes]
    shape: tuple[int, int]
    bits: int
    block_size: int | None


class FrameSource(Protocol):
    """A replayable source of compressed detector frames."""

    def frames(self, compression: str, stream_format: str,
               channels: tuple[str, ...]) -> Iterator[Frame]: ...


class DatasetFrameSource:
    """Adapt eigersim's HDF5, cache and built-in synthetic readers to FrameSource."""

    def __init__(self, filename: str | Path | None, shape: tuple[int, int], bit_depths):
        self.filename = filename
        self.shape = shape
        self.bit_depths = bit_depths

    def frames(self, compression: str = 'bslz4', stream_format: str = 'cbor',
               channels=('threshold_1',)) -> Iterator[Frame]:
        for payloads, dtype in frames_iter(self.filename, self.shape, compression, self.bit_depths,
                                           channels, stream_format):
            block_size = (BITSHUFFLE_BLOCK_BYTES if compression == 'bslz4' else
                          LZ4_BLOCK_BYTES if stream_format == 'cbor' else None)
            yield Frame(payloads, self.shape, dtype.itemsize * 8, block_size)


class Cu2OFrameSource:
    """Read one Cu2O scan a file chunk at a time and emit detector-compressed frames."""

    def __init__(self, data, number: int, shape: tuple[int, int]):
        self.data = data
        self.number = number
        self.shape = shape
        self.bits = 32
        self.block_size = BITSHUFFLE_BLOCK_BYTES

    def frames(self, compression: str = 'bslz4', stream_format: str = 'cbor',
               channels=('threshold_1',)) -> Iterator[Frame]:
        with h5py.File(scan_path(self.data, self.number)) as file:
            images, bad = file['measured/diffraction_patterns'], file['measured/mask'][:] == 0
            for begin in range(0, len(images), CU2O_READ_BLOCK):
                block = images[begin:begin + CU2O_READ_BLOCK].astype(numpy.uint32)
                block[:, bad] = INVALID
                for image in block:
                    payload = compress(image, 'bslz4', 'cbor')
                    yield Frame({'threshold_1': payload}, self.shape, self.bits, self.block_size)
