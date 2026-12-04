"""Indexed bslz4 frames: the device library's table of blocks is bslz4_index's, a malformed image has none,
and what a decoder or a writer takes from such a frame is the image."""

import struct
import sys
from pathlib import Path

import bitshuffle
import bitshuffle.h5
import h5py
import numpy as np
import pytest

from device import _device

sys.path.insert(0, str(Path(__file__).parent.parent / "blocks/transforms"))
from bslz4_index import block_table, end_of  # noqa: E402

SHAPES = [(512, 512), (100, 77), (3, 5), (1, 1), (2068, 2162)]


def bslz4(image, block_bytes=8192):
    """The image as the HDF5 bitshuffle filter and DECTRIS write it."""
    body = bitshuffle.compress_lz4(image, block_bytes // image.dtype.itemsize).tobytes()
    return struct.pack(">QI", image.nbytes, block_bytes) + body


def indexed(data, itemsize):
    """The frame of publish_bslz4_indexed: the bytes, padding to a multiple of 4, the table."""
    table = _device.bslz4_table(np.frombuffer(data, np.uint8), itemsize)
    table_at = (len(data) + 3) // 4 * 4
    return data + bytes(table_at - len(data)) + table.astype("<u4").tobytes(), table_at


def image_of(shape, dtype):
    random = np.random.default_rng(7)
    rows, columns = np.indices(shape)
    return ((rows * 3 + columns) % 251 + random.integers(0, 4, shape)).astype(dtype)


@pytest.mark.parametrize("block_bytes", [8192, 4096])
@pytest.mark.parametrize("shape", SHAPES)  # 100 x 77 and 3 x 5 leave raw elements after the blocks
@pytest.mark.parametrize("dtype", ["u1", "<u2", "<u4"])
def test_the_table_is_bslz4_index_s(shape, dtype, block_bytes):
    image = image_of(shape, dtype)
    data = bslz4(image, block_bytes)
    table = _device.bslz4_table(np.frombuffer(data, np.uint8), image.dtype.itemsize)
    assert table.dtype == np.uint32
    assert np.array_equal(table, block_table(data, image.size, image.dtype.itemsize, block_bytes))


def malformed():
    image = np.arange(1003, dtype="<u2")  # 3 elements follow the block raw
    good = bslz4(image)
    return {
        "short header": good[:11],
        "block size 0": struct.pack(">QI", image.nbytes, 0) + good[12:],
        "odd block size": struct.pack(">QI", image.nbytes, 8191) + good[12:],
        "odd image size": struct.pack(">QI", image.nbytes + 1, 8192) + good[12:],
        "block past the end": good[:12] + struct.pack(">I", 1 << 30) + good[16:],
        "raw elements past the end": good[:-1],
    }


@pytest.mark.parametrize("name", malformed())
def test_a_malformed_image_has_no_table(name):
    with pytest.raises(ValueError):
        _device.bslz4_table(np.frombuffer(malformed()[name], np.uint8), 2)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_bslz4_bytes_of_a_frame_are_the_image(shape, tmp_path):
    """As bslz4_decode decodes them on the CPU, and as write_hdf5 stores them."""
    image = image_of(shape, "<u2")
    data = bslz4(image)
    frame, table_at = indexed(data, 2)
    end = end_of(np.frombuffer(frame, np.uint8), table_at, image.size, 2)
    assert frame[:end] == data
    assert np.array_equal(bitshuffle.decompress_lz4(np.frombuffer(frame[12:end], np.uint8), shape, image.dtype,
                                                    4096), image)
    with h5py.File(tmp_path / "images.h5", "w") as file:
        images = file.create_dataset("data", (1, *shape), "<u2", chunks=(1, *shape), compression=bitshuffle.h5.H5FILTER,
                                     compression_opts=(0, bitshuffle.h5.H5_COMPRESS_LZ4))
        images.id.write_direct_chunk((0, 0, 0), frame[:end])
    with h5py.File(tmp_path / "images.h5") as file:
        assert np.array_equal(file["data"][0], image)


def test_the_gpu_decodes_a_frame_with_its_table():
    """As bslz4_decode does with memory = cuda:N: the table is a view of the frame."""
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no GPU")
    from bslz4_gpu import decode

    for shape in SHAPES:
        image = image_of(shape, "<u4")
        frame, table_at = indexed(bslz4(image), 4)
        data = cupy.asarray(np.frombuffer(frame, np.uint8))
        assert np.array_equal(decode(data[:table_at], shape, image.dtype, 8192, data[table_at:].view(np.uint32)).get(),
                              image)
