"""How fast the GPU bslz4 decoder decodes EIGER-sized frames, against a detector's frame rate.

Each frame is encoded here, on the CPU, as DECTRIS and HDF5's bitshuffle filter write it, put in GPU
memory once, as if it had just arrived there, and decoded again and again. Each kernel is timed with
CUDA events. The first decode of each frame is checked byte for byte against the image.

The counts are Poisson with the given mean, plus some Bragg-like spots: the compression ratio, and so
the decoder's work, depends on the counts far more than on anything else. --means sweeps them.

Then the same frame is decoded on N CUDA streams at once, for each N of --concurrent: frames overlap,
so what one frame waits for, others fill. Its rate is frames decoded a second, all streams together.

Each point is measured twice: as the decoder finds the blocks itself (walk), and with the table of
where they start that bslz4_index makes on the CPU, as the receiver of the detector's stream would
(table). The CPU's time to make the table is shown; it is pure Python here.

    python tools/bslz4_probe.py                          # EIGER2 16M, 32-bit, at 2000 Hz
    python tools/bslz4_probe.py --means 0.05,1 --dtype u2
    python tools/bslz4_probe.py --check-only             # the encoder against the bitshuffle library
"""
import argparse
import json
from pathlib import Path
import statistics
import struct
import sys
import time

import numpy as np

def bitshuffle_blocks(blocks):
    """(count, n, size) bytes of `count` blocks of n elements, bit-transposed as bitshuffle does: bit k
    of byte j of element i goes to bit i % 8 of byte (j * 8 + k) * n / 8 + i / 8 of its block."""
    bits = np.unpackbits(blocks, axis=2, bitorder="little")  # (count, n, size * 8)
    return np.packbits(bits.transpose(0, 2, 1), axis=2, bitorder="little").reshape(len(blocks), -1)


def bslz4(image, block_bytes=8192):
    """The image as DECTRIS and HDF5's bitshuffle filter write it: the decoded size (8 bytes) and the
    block size in bytes (4), big-endian; each block as a 4-byte big-endian length and its LZ4 data; the
    last elements, fewer than 8, raw. With the bitshuffle library, its own bytes, as a detector's; without
    it, the same format, though LZ4 may choose other matches."""
    try:
        import bitshuffle
    except ImportError:
        bitshuffle = None
    if bitshuffle is not None:
        body = bitshuffle.compress_lz4(np.ascontiguousarray(image), block_bytes // image.dtype.itemsize)
        return struct.pack(">QI", image.nbytes, block_bytes) + body.tobytes()
    import lz4.block

    size = image.dtype.itemsize
    block = block_bytes // size
    data = np.ascontiguousarray(image).reshape(-1).view(np.uint8).reshape(-1, size)
    elements = len(data)
    full, remainder = divmod(elements, block)
    last = remainder - remainder % 8
    parts = [struct.pack(">QI", image.nbytes, block_bytes)]

    def add(shuffled):
        for row in shuffled:
            packed = lz4.block.compress(row.tobytes(), store_size=False)
            parts.append(struct.pack(">I", len(packed)))
            parts.append(packed)

    step = 256  # blocks at a time: the bits of a whole frame would take eight times its size
    for start in range(0, full, step):
        count = min(step, full - start)
        add(bitshuffle_blocks(data[start * block:(start + count) * block].reshape(count, block, size)))
    if last:
        add(bitshuffle_blocks(data[full * block:full * block + last].reshape(1, last, size)))
    parts.append(data[full * block + last:].tobytes())
    return b"".join(parts)


def frame(shape, dtype, mean, seed=7):
    """Counts as a diffraction detector sees them: Poisson background and some bright spots."""
    random = np.random.default_rng(seed)
    image = random.poisson(mean, shape)
    rows, columns = shape
    for _ in range(200):
        y, x = random.integers(4, rows - 4), random.integers(4, columns - 4)
        image[y - 2:y + 3, x - 2:x + 3] += random.integers(50, 5000)
    top = np.iinfo(dtype).max
    return np.minimum(image, top).astype(dtype)


def check_encoder(args):
    """Whether the bitshuffle library decodes what bslz4() writes, for sizes that fill blocks and that
    do not. Needs no GPU."""
    import bitshuffle

    cases = [((512, 512), "u1"), ((100, 77), "<u2"), ((3, 5), "<u4"), ((2068, 2162), "<u4"),
             ((515, 1030), "<u2"), (args.shape, args.dtype)]
    for shape, name in cases:
        dtype = np.dtype(name)
        image = frame(shape, dtype, 1.0) if min(shape) > 8 else np.arange(
            np.prod(shape), dtype=dtype).reshape(shape)
        encoded = bslz4(image, args.block_bytes)
        block = args.block_bytes // dtype.itemsize
        back = bitshuffle.decompress_lz4(np.frombuffer(encoded[12:], np.uint8), shape, dtype, block)
        ok = np.array_equal(back, image)
        print(f"{'x'.join(map(str, shape)):>10} {dtype.str:>4}  {len(encoded):>10} bytes  "
              f"{'same as the bitshuffle library' if ok else 'DIFFERS'}")
        if not ok:
            return 1
    return 0


def probe(args):
    import cupy

    sys.path.insert(0, str(args.decoder))
    import bslz4_gpu
    import bslz4_index

    cupy.cuda.Device(args.gpu).use()
    name = cupy.cuda.runtime.getDeviceProperties(args.gpu)["name"]
    name = name.decode() if isinstance(name, bytes) else name
    KERNELS = bslz4_gpu.KERNELS
    records, timing = [], [True]  # timing is off while frames overlap: events would only cost
    kernels = bslz4_gpu._kernels

    def timed(label, kernel):
        def call(*a, **k):
            if not timing[0]:
                return kernel(*a, **k)
            start, end = cupy.cuda.Event(), cupy.cuda.Event()
            start.record()
            kernel(*a, **k)
            end.record()
            records.append((label, start, end))
        return call

    bslz4_gpu._kernels = lambda: tuple(timed(label, kernel) for label, kernel in zip(KERNELS, kernels()))
    dtype = np.dtype(args.dtype)
    print(f"# {name} (GPU {args.gpu}), {'x'.join(map(str, args.shape))} {dtype.str}, "
          f"{args.block_bytes}-byte blocks, {args.repeats} decodes a point, target {args.rate:g} Hz")
    print(f"{'mean':>6} {'ratio':>6} {'blocks':>6} {'CPU ms':>7} {'ms':>7} {'GB/s':>6} {'f/s':>6} "
          f"{'GPUs':>5} {'find':>6} {'lz4':>6} {'unshuf':>6} {'other':>6}  "
          + " ".join(f"{f'x{n} f/s':>8}" for n in args.concurrent) + f" {'GPUs':>5}")
    out = open(args.json, "a") if args.json else None
    status = 0
    for mean in args.means:
        image = frame(args.shape, dtype, mean)
        t = time.perf_counter()
        encoded = bslz4(image, args.block_bytes)
        encode_s = time.perf_counter() - t
        data = cupy.asarray(np.frombuffer(encoded, np.uint8))
        expected = cupy.asarray(image)
        # The table as the receiver would make it, where the image arrives: on the CPU, from the bytes.
        walks = []
        for _ in range(max(5, args.repeats // 4)):
            t = time.perf_counter()
            table = bslz4_index.block_table(encoded, image.size, dtype.itemsize, args.block_bytes)
            walks.append((time.perf_counter() - t) * 1000)
        table_cpu_ms = statistics.median(walks)
        on_gpu = cupy.asarray(table)
        for path, given, block_bytes in (("walk", None, None), ("table", on_gpu, args.block_bytes)):
            for _ in range(2):  # compiles the kernels, and fills the memory pool
                first = bslz4_gpu.decode(data, args.shape, dtype, block_bytes, given)
            cupy.cuda.Device().synchronize()
            if not bool(cupy.array_equal(first, expected)):
                print(f"{mean:>6g} {path}: DECODED WRONG: the GPU's image is not the one encoded")
                status = 1
                continue
            del first
            totals, parts = [], {k: [] for k in KERNELS}
            for _ in range(args.repeats):
                records.clear()
                start, end = cupy.cuda.Event(), cupy.cuda.Event()
                start.record()
                bslz4_gpu.decode(data, args.shape, dtype, block_bytes, given)
                end.record()
                end.synchronize()
                totals.append(cupy.cuda.get_elapsed_time(start, end))
                for label, s, e in records:
                    parts[label].append(cupy.cuda.get_elapsed_time(s, e))
            ms = statistics.median(totals)
            kernel_ms = {k: statistics.median(v) if v else 0.0 for k, v in parts.items()}
            timing[0] = False
            overlapped = {}
            for n in args.concurrent:
                rate = overlap(cupy, bslz4_gpu, data, args.shape, dtype, args.block_bytes, n,
                               args.repeats, expected, given)
                if rate is None:
                    status = 1
                overlapped[n] = rate
            timing[0] = True
            best = max((r for r in overlapped.values() if r), default=None)
            fps = 1000 / ms
            find = kernel_ms["find_blocks"] + kernel_ms["read_blocks"]
            point = dict(gpu=name, shape=list(args.shape), dtype=dtype.str, mean=mean, path=path,
                         block_bytes=args.block_bytes, blocks=len(table), decoded_bytes=image.nbytes,
                         encoded_bytes=len(encoded), ratio=image.nbytes / len(encoded),
                         table_cpu_ms=table_cpu_ms if path == "table" else None,
                         decode_ms=ms, decode_ms_all=totals, kernel_ms=kernel_ms,
                         decoded_GB_per_second=image.nbytes / ms / 1e6, frames_per_second=fps,
                         rate=args.rate, gpus_for_rate=args.rate / fps,
                         overlapped_frames_per_second={str(n): r for n, r in overlapped.items()},
                         gpus_for_rate_overlapped=args.rate / best if best else None,
                         encode_seconds=encode_s)
            if out:
                out.write(json.dumps(point) + "\n")
            cpu = f"{table_cpu_ms:>7.2f}" if path == "table" else f"{'':>7}"
            print(f"{mean:>6g} {point['ratio']:>6.1f} {len(table):>6} {cpu} {ms:>7.3f} "
                  f"{point['decoded_GB_per_second']:>6.1f} {fps:>6.0f} {args.rate / fps:>5.1f} "
                  f"{find:>6.3f} {kernel_ms['lz4']:>6.3f} {kernel_ms['unshuffle']:>6.3f} "
                  f"{ms - sum(kernel_ms.values()):>6.3f}  "
                  + " ".join(f"{r:>8.0f}" if r else f"{'wrong':>8}" for r in overlapped.values())
                  + (f" {args.rate / best:>5.2f}" if best else f" {'':>5}") + f"  {path}")
    if out:
        out.close()
    print("# walk: one GPU thread finds the blocks; table: the CPU found them (CPU ms, in Python here),"
          " and a GPU thread a block reads its length. find is find_blocks or read_blocks. ms and f/s:"
          " one frame at a time; xN f/s: N CUDA streams at once; the last GPUs: what the target rate"
          " needs at the best of those. GB/s is decoded bytes")
    return status


def overlap(cupy, bslz4_gpu, data, shape, dtype, block_bytes, streams, repeats, expected, table=None):
    """Frames a second, decoding on `streams` CUDA streams at once, round robin; None if a decoded
    frame differs from the image."""
    lanes = [cupy.cuda.Stream(non_blocking=True) for _ in range(streams)]
    frames = max(repeats, 4) * streams
    last = []
    for lane in lanes:  # each stream's share of the memory pool
        with lane:
            last.append(bslz4_gpu.decode(data, shape, dtype, block_bytes, table))
    cupy.cuda.Device().synchronize()
    last.clear()
    start = time.perf_counter()
    for i in range(frames):
        with lanes[i % streams]:
            image = bslz4_gpu.decode(data, shape, dtype, block_bytes, table)
        if i >= frames - streams:
            last.append(image)
        del image
    cupy.cuda.Device().synchronize()
    seconds = time.perf_counter() - start
    if not all(bool(cupy.array_equal(image, expected)) for image in last):
        return None
    return frames / seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape", default="4362x4148",
                        type=lambda s: tuple(int(n) for n in s.lower().split("x")),
                        help="rows x columns (4362x4148, an EIGER2 16M)")
    parser.add_argument("--dtype", default="<u4", help="pixel type: u1, <u2 or <u4 (<u4)")
    parser.add_argument("--means", default=[0.01, 0.1, 1.0, 10.0],
                        type=lambda s: [float(n) for n in s.split(",")],
                        help="mean counts a pixel, each a row (0.01,0.1,1,10)")
    parser.add_argument("--block-bytes", type=int, default=8192, help="bitshuffle block (8192)")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--rate", type=float, default=2000, help="the detector's frame rate (2000)")
    parser.add_argument("--gpu", type=int, default=0, help="the GPU, as CUDA numbers it (0)")
    parser.add_argument("--decoder", type=Path,
                        default=Path(__file__).resolve().parent.parent / "blocks/transforms",
                        help="the directory of bslz4_gpu.py")
    parser.add_argument("--concurrent", default=[1, 4, 8, 16, 32],
                        type=lambda s: [int(n) for n in s.split(",")],
                        help="CUDA streams decoding at once, each a column (1,4,8,16,32)")
    parser.add_argument("--json", help="append each point's JSON line to this file")
    parser.add_argument("--check-only", action="store_true",
                        help="check the encoder against the bitshuffle library, without a GPU")
    args = parser.parse_args()
    return check_encoder(args) if args.check_only else probe(args)


if __name__ == "__main__":
    sys.exit(main())
