"""CPU-sized checks for the synthetic EIGER ptychography source.

Run with ``pixi run -e sim python tools/ptycho_sim_smoke.py``. CUDA is optional.
"""

from argparse import Namespace
import tempfile
from pathlib import Path
import struct

import bitshuffle
import h5py
import numpy as np

from blocks.ptycho_sim import BLOCK_BYTES, compress, run


def generate(directory, name, photons, seed=3):
    args = Namespace(out=directory / f"{name}.h5", size=(512, 512), bits=16, photons=photons,
                     positions=3, scan="spiral", step=0.3, defocus=1.5e-3, object="siemens", seed=seed,
                     beamstop=None, gaps=False, workers=2)
    summary = run(args)
    return args.out, summary


def chunk_bytes(path, row=0):
    with h5py.File(path) as file:
        return file["entry/data/data"].id.read_direct_chunk((row, 0, 0))[1]


def main():
    with tempfile.TemporaryDirectory(prefix="ptycho-sim-") as temporary:
        directory = Path(temporary)
        low_path, low = generate(directory, "low", 1e4)
        high_path, high = generate(directory, "high", 1e7)
        repeat_path, _ = generate(directory, "repeat", 1e4)
        assert high["median_bytes"] > low["median_bytes"], (low, high)
        assert chunk_bytes(low_path) == chunk_bytes(repeat_path), "same seed did not reproduce chunk bytes"

        tail_image = np.arange(515 * 1030, dtype="<u2").reshape(515, 1030)
        tail_frame = compress(tail_image)
        tail_back = bitshuffle.decompress_lz4(np.frombuffer(tail_frame[12:], np.uint8), tail_image.shape,
                                              tail_image.dtype, BLOCK_BYTES // tail_image.dtype.itemsize)
        np.testing.assert_array_equal(tail_back, tail_image)

        with h5py.File(low_path) as file:
            dataset = file["entry/data/data"]
            decoded = dataset[0]
            assert decoded.shape == (512, 512) and decoded.dtype == np.dtype("<u2")
            body = chunk_bytes(low_path)
            decoded_bytes, block_bytes = struct.unpack(">QI", body[:12])
            assert decoded_bytes == decoded.nbytes
            assert block_bytes == 8192
            raw = bitshuffle.decompress_lz4(np.frombuffer(body[12:], np.uint8), decoded.shape, decoded.dtype,
                                             BLOCK_BYTES // decoded.dtype.itemsize)
            np.testing.assert_array_equal(raw, decoded)
            np.testing.assert_array_equal(dataset[0], decoded)
            encoded = compress(decoded)
            assert encoded == body, "HDF5 chunk differs from the EIGER bslz4 frame"
            assert dataset.id.get_create_plist().get_filter(0)[0] == 32008
        print("ptycho simulator smoke checks passed")


if __name__ == "__main__":
    main()
