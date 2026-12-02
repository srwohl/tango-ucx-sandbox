"""The GPU bslz4 decoder gives what the bitshuffle library gives, for sizes that fill blocks and that do not."""

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")
try:
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    pytest.skip("no GPU", allow_module_level=True)
import bitshuffle

sys.path.insert(0, str(Path(__file__).parent.parent / "blocks/transforms"))
from bslz4_gpu import decode  # noqa: E402

BLOCK_BYTES = 8192


def bslz4(image):
    """The image as the HDF5 bitshuffle filter and DECTRIS write it."""
    block = BLOCK_BYTES // image.dtype.itemsize
    body = bitshuffle.compress_lz4(image, block).tobytes()
    return struct.pack(">QI", image.nbytes, BLOCK_BYTES) + body


@pytest.mark.parametrize("shape", [(512, 512), (100, 77), (3, 5), (2068, 2162)])
@pytest.mark.parametrize("dtype", ["u1", "<u2", "<u4"])
def test_matches_the_bitshuffle_library(shape, dtype):
    random = np.random.default_rng(7)
    dtype = np.dtype(dtype)
    # Counts with some structure, so that LZ4 finds matches, and some noise, so that it has literals.
    rows, columns = np.indices(shape)
    image = ((rows * 3 + columns) % 251 + random.integers(0, 4, shape)).astype(dtype)
    image[::7, ::5] = np.iinfo(dtype).max
    data = cupy.asarray(np.frombuffer(bslz4(image), np.uint8))
    assert np.array_equal(decode(data, shape, dtype).get(), image)
