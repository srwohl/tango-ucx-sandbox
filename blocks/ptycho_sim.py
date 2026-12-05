"""Generate synthetic ptychography frames in the EIGER bslz4/HDF5 format.

Run with ``pixi run -e sim python -m blocks.ptycho_sim --out frames.h5``.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import json
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import h5py
import numpy as np

from blocks.datasets import NANOMAX

BLOCK_BYTES = 8192
DTYPES = {8: "u1", 16: "<u2", 32: "<u4"}


def parse_size(value):
    """Parse width x height, as in the generator CLI."""
    try:
        width, height = (int(part) for part in value.lower().split("x"))
    except (ValueError, AttributeError) as error:
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT") from error
    if width < 1 or height < 1:
        raise argparse.ArgumentTypeError("size dimensions must be positive")
    return width, height


def fast_fft_size(n):
    """The smallest even integer >= n whose prime factors are only 2, 3 and 5."""
    size = n + n % 2
    while True:
        rest = size
        for prime in (2, 3, 5):
            while rest % prime == 0:
                rest //= prime
        if rest == 1:
            return size
        size += 2


def far_field_probe(geometry, fft_size, defocus):
    """The probe of a square lens, from its pupil in the detector plane (no near-field propagation limit)."""
    dtheta = geometry.pixel / geometry.distance
    center = fft_size // 2
    angles = (np.arange(fft_size) - center) * dtheta
    tx, ty = np.meshgrid(angles, angles)
    half = geometry.aperture / (2 * geometry.focal_length)
    pupil = (np.abs(tx) <= half) & (np.abs(ty) <= half)
    field = pupil * np.exp(1j * np.pi * defocus * (tx ** 2 + ty ** 2) / geometry.wavelength)
    probe = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(field)))
    return probe.astype(np.complex64)


def py_nx_model(args, fft_size):
    """Build the object, focused probe and scan with PyNX, without making a data cube."""
    os.environ.setdefault("PYNX_PU", "cpu")
    np.random.seed(args.seed)
    from pynx.ptycho.simulation import Simulation
    from pynx.ptycho.shape import calc_obj_shape, get_view_coord

    geometry = NANOMAX.geometry
    wavelength = geometry.wavelength
    detector_pixel = geometry.pixel
    detector_distance = geometry.distance
    object_pixel = wavelength * detector_distance / (fft_size * detector_pixel)

    if args.object.lower() == "siemens":
        obj = None
        obj_info = {"type": "siemens"}
    else:
        obj_path = Path(args.object)
        if obj_path.suffix.lower() == ".npy":
            image = np.load(obj_path)
        elif obj_path.suffix.lower() in (".h5", ".hdf5"):
            with h5py.File(obj_path) as source:
                candidates = [dataset for dataset in source.values() if isinstance(dataset, h5py.Dataset)]
                if not candidates:
                    raise ValueError(f"no root image dataset in {obj_path}")
                image = candidates[0][()]
        else:
            try:
                from PIL import Image

                with Image.open(obj_path) as source:
                    if source.mode in ("1", "L", "I", "F", "I;16", "I;16B", "I;16L"):
                        image = np.asarray(source)
                    else:
                        image = np.asarray(source.convert("L"))
            except (ImportError, OSError):
                import fabio

                image = fabio.open(str(obj_path)).data
        image = np.asarray(image)
        if image.ndim != 2 or not image.size:
            raise ValueError("custom object must be a non-empty 2-D image")
        image = image.astype(np.float32)
        image -= image.min()
        scale = float(image.max())
        amplitude = image / scale if scale else image
        obj = np.exp(-0.15 * amplitude + 1j * (2 * np.pi * amplitude)).astype(np.complex64)
        obj_info = {"type": "custom"}

    if geometry.aperture and geometry.focal_length:
        probe, probe_info = far_field_probe(geometry, fft_size, args.defocus), {}
    else:
        probe = None
        probe_info = {"type": "focus", "shape": (fft_size, fft_size),
                      "aperture": (geometry.aperture, geometry.aperture),
                      "focal_length": geometry.focal_length,
                      "defocus": args.defocus}

    simulation = Simulation(
        obj=obj,
        obj_info=obj_info,
        probe=probe,
        probe_info=probe_info,
        scan_info={"type": args.scan, "n_scans": args.positions,
                   "scan_step_pix": args.step * 1e-6 / object_pixel, "integer_values": True},
        data_info={"wavelength": wavelength, "detector_distance": detector_distance,
                   "detector_pixel_size": detector_pixel},
        verbose=0,
        prec="single",
    )
    simulation.make_obj()
    if probe is None:
        simulation.make_probe()
    simulation.make_scan()
    extent = calc_obj_shape(*simulation.scan.values, probe_shape=simulation.probe.values.shape)
    simulation.make_obj_true(extent)
    return np.asarray(simulation.obj.values, dtype=np.complex64), \
        np.asarray(simulation.probe.values, dtype=np.complex64), \
        np.asarray(simulation.scan.values[0], dtype=np.int64), \
        np.asarray(simulation.scan.values[1], dtype=np.int64), object_pixel, get_view_coord


def array_backend():
    """Return CuPy when it can see a working GPU, otherwise NumPy."""
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return cupy
    except (ImportError, RuntimeError, OSError):
        pass
    return np


def frames(args, width, height):
    """Yield Poisson sampled detector images from PyNX's object/probe/scan model."""
    fft_size = fast_fft_size(max(width, height))
    object_, probe, posx, posy, object_pixel, get_view_coord = py_nx_model(args, fft_size)
    xp = array_backend()
    use_gpu = xp is not np
    object_xp = xp.asarray(object_)
    probe_xp = xp.asarray(probe)
    random = xp.random.RandomState(args.seed) if use_gpu else np.random.default_rng(args.seed)
    dtype = np.dtype(DTYPES[args.bits])
    max_count = np.iinfo(dtype).max
    crop_y = (fft_size - height) // 2
    crop_x = (fft_size - width) // 2
    beamstop = args.beamstop
    center = fft_size // 2

    for x, y in zip(posx, posy):
        # PyNX scan coordinates are relative to the object center; keep the probe window in bounds.
        left, top = get_view_coord(object_.shape, probe.shape, x, y)
        window = object_xp[top:top + fft_size, left:left + fft_size]
        wave = probe_xp * window
        intensity = xp.abs(xp.fft.fftshift(xp.fft.fft2(wave))) ** 2
        intensity = intensity[crop_y:crop_y + height, crop_x:crop_x + width]
        total = float(intensity.sum().item() if use_gpu else intensity.sum())
        mean = intensity * (args.photons / total if total else 0)
        counts = random.poisson(mean)
        if beamstop is not None:
            yy, xx = xp.ogrid[:height, :width]
            mask = (yy + crop_y - center) ** 2 + (xx + crop_x - center) ** 2 < beamstop ** 2
            counts[mask] = 0
        if args.gaps:
            # EIGER2 X 16M's inter-module gaps in the recorded detector geometry.
            for left_gap in range(1028, width, 1040):
                counts[:, left_gap:min(left_gap + 12, width)] = max_count
            for top_gap in range(512, height, 550):
                counts[top_gap:min(top_gap + 38, height), :] = max_count
        counts = xp.clip(counts, 0, max_count).astype(dtype, copy=False)
        if use_gpu:
            counts = xp.asnumpy(counts)
        yield np.ascontiguousarray(counts)


def compress(image):
    """Return the EIGER network header and bitshuffle/LZ4 body for one image."""
    import bitshuffle

    image = np.ascontiguousarray(image)
    block_elements = BLOCK_BYTES // image.dtype.itemsize
    body = bitshuffle.compress_lz4(image, block_elements).tobytes()
    return struct.pack(">QI", image.nbytes, BLOCK_BYTES) + body


def run(args):
    import bitshuffle.h5

    width, height = args.size
    dtype = np.dtype(DTYPES[args.bits])
    rows = iter(frames(args, width, height))
    first = next(rows)
    rows = chain((first,), rows)
    image_bytes = height * width * dtype.itemsize
    memory_workers = max(1, (512 * 1024**2) // image_bytes)
    workers = min(args.workers or 8, os.cpu_count() or 1, args.positions, memory_workers)
    start = time.perf_counter()
    sizes = []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, h5py.File(out, "w") as file:
        entry = file.create_group("entry")
        data = entry.create_group("data")
        dataset = data.create_dataset(
            "data", (args.positions, height, width), dtype,
            chunks=(1, height, width),
            compression=bitshuffle.h5.H5FILTER,
            compression_opts=(0, bitshuffle.h5.H5_COMPRESS_LZ4),
        )
        futures = deque()
        for index, image in enumerate(rows):
            futures.append((index, pool.submit(compress, image)))
            if len(futures) >= workers:
                row, future = futures.popleft()
                encoded = future.result()
                dataset.id.write_direct_chunk((row, 0, 0), encoded, filter_mask=0)
                sizes.append(len(encoded))
        while futures:
            row, future = futures.popleft()
            encoded = future.result()
            dataset.id.write_direct_chunk((row, 0, 0), encoded, filter_mask=0)
            sizes.append(len(encoded))
        file.attrs["generator"] = "PyNX ptychography"
        file.attrs["block_bytes"] = BLOCK_BYTES
        file.attrs["photons_per_frame"] = args.photons
        file.attrs["seed"] = args.seed
    elapsed = time.perf_counter() - start
    decoded_bytes = height * width * dtype.itemsize
    median_bytes = float(np.median(sizes))
    if median_bytes.is_integer():
        median_bytes = int(median_bytes)
    xp = array_backend()
    backend = {"backend": "numpy"}
    if xp is not np:
        backend = {"backend": "cupy",
                   "gpu": xp.cuda.runtime.getDeviceProperties(0)["name"].decode()}
    result = {**backend, "frames": len(sizes), "median_bytes": median_bytes,
              "max_bytes": max(sizes), "ratio": decoded_bytes / median_bytes,
              "seconds": elapsed}
    print(json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", default="4148x4362", type=parse_size,
                        help="detector width x height (default: 4148x4362)")
    parser.add_argument("--bits", type=int, choices=DTYPES, default=16)
    parser.add_argument("--photons", type=float, default=1e8)
    parser.add_argument("--positions", type=int, default=1000)
    parser.add_argument("--scan", choices=("spiral", "raster"), default="spiral")
    parser.add_argument("--step", type=float, default=0.3,
                        help="spiral step in micrometres (default: 0.3)")
    parser.add_argument("--defocus", type=float, default=NANOMAX.geometry.defocus)
    parser.add_argument("--object", default="siemens", help="siemens or an image file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beamstop", type=float, metavar="R", help="zero pixels within this detector radius")
    parser.add_argument("--gaps", action="store_true", help="mark central detector gaps with the maximum value")
    parser.add_argument("--workers", type=int, help="compression workers (default: bounded CPU count)")
    args = parser.parse_args(argv)
    valid = (np.isfinite(args.photons) and args.photons >= 0
             and args.positions >= 1
             and np.isfinite(args.step) and args.step > 0
             and np.isfinite(args.defocus)
             and (args.beamstop is None or np.isfinite(args.beamstop) and args.beamstop >= 0)
             and 0 <= args.seed <= np.iinfo(np.uint32).max
             and (args.workers is None or args.workers >= 1))
    if not valid:
        parser.error("photons must be finite and non-negative; positions and workers positive; step positive; "
                     "defocus finite; beamstop finite and non-negative; seed an unsigned 32-bit integer")
    run(args)


if __name__ == "__main__":
    main()
