"""Whether one GPU decodes EIGER frames and runs ePIE on them at the detector's rate, in three streams.

    stream 1  decode batch N+1: bslz4 with its table of blocks (bslz4_gpu), then the middle `crop` pixels
              of each image as amplitudes and a mask of valid pixels
    stream 2  ePIE on batch N: each frame's window of the object times the probe, a batched cuFFT, the
              measured amplitudes put in, the inverse cuFFT, and the change added to the object
    stream 3  the results of batch N-1 to pinned host memory: each frame's updated window of the object

Each stage is first measured alone, then all three overlapping, so the table shows what overlapping buys.
Decoding and ePIE share the GPU's cores; the copy to the host has a copy engine of its own.

The ePIE is batched: the changes of a batch's frames are added to the object together, where ePIE
proper updates the object after each frame. Its cost is what this measures; it converges differently.
The probe is not updated.

    python tools/ptycho_pipeline_probe.py --gpu 1
    python tools/ptycho_pipeline_probe.py --gpu 1 --crops 256,512,1024 --batch 64
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bslz4_probe import bslz4, frame  # noqa: E402

SOURCE = r"""
#include <cupy/complex.cuh>

// wave = probe * the frame's window of the object; the window is also kept, as the result to send.
extern "C" __global__ void windows(const complex<float> *object, int extent, const complex<float> *probe,
                                   int size, const int *corners, int frames, complex<float> *wave,
                                   complex<float> *window)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long area = (long long)size * size;
    if(i >= area * frames)
        return;
    int f = i / area, p = i % area, y = p / size, x = p % size;
    complex<float> o = object[(long long)(corners[2 * f] + y) * extent + corners[2 * f + 1] + x];
    window[i] = o;
    wave[i] = probe[p] * o;
}

// The modulus constraint: the measured amplitude, with the model's phase, where the pixel is valid.
extern "C" __global__ void measure(complex<float> *detector, const float *amplitude, const bool *valid,
                                   long long count)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= count || !valid[i])
        return;
    complex<float> d = detector[i];
    detector[i] = d * (amplitude[i] / (abs(d) + 1e-6f));
}

// The change of each frame's window, (exit - wave) * conj(probe) * step, added to the object. Windows
// overlap, so the adds are atomic; the real and imaginary parts are two floats.
extern "C" __global__ void update(float *object, int extent, const complex<float> *probe, int size,
                                  const int *corners, int frames, const complex<float> *exit,
                                  const complex<float> *wave, float step)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long area = (long long)size * size;
    if(i >= area * frames)
        return;
    int f = i / area, p = i % area, y = p / size, x = p % size;
    complex<float> change = (exit[i] - wave[i]) * conj(probe[p]) * step;
    long long at = (long long)(corners[2 * f] + y) * extent + corners[2 * f + 1] + x;
    atomicAdd(object + 2 * at, change.real());
    atomicAdd(object + 2 * at + 1, change.imag());
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape", default="4362x4148",
                        type=lambda s: tuple(int(n) for n in s.lower().split("x")),
                        help="the detector's rows x columns (4362x4148, an EIGER2 16M)")
    parser.add_argument("--dtype", default="<u4")
    parser.add_argument("--mean", type=float, default=1.0, help="mean counts a pixel (1)")
    parser.add_argument("--crops", default=[256, 512],
                        type=lambda s: [int(n) for n in s.split(",")],
                        help="the middle pixels of each frame ePIE uses, square, each a row (256,512)")
    parser.add_argument("--batch", type=int, default=32, help="frames a batch (32)")
    parser.add_argument("--batches", type=int, default=30, help="batches measured (30)")
    parser.add_argument("--decode-streams", type=int, default=4,
                        help="streams decoding the frames of a batch at once (4): one decode at a "
                             "time leaves most of the GPU idle")
    parser.add_argument("--rate", type=float, default=2000, help="the detector's frame rate (2000)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--decoder", type=Path,
                        default=Path(__file__).resolve().parent.parent / "blocks/transforms")
    parser.add_argument("--json", help="append each point's JSON line to this file")
    args = parser.parse_args()

    import cupy
    import cupyx

    sys.path.insert(0, str(args.decoder))
    import bslz4_gpu
    import bslz4_index

    cupy.cuda.Device(args.gpu).use()
    name = cupy.cuda.runtime.getDeviceProperties(args.gpu)["name"]
    name = name.decode() if isinstance(name, bytes) else name
    module = cupy.RawModule(code=SOURCE)
    k_windows, k_measure, k_update = (module.get_function(n) for n in ("windows", "measure", "update"))
    dtype = np.dtype(args.dtype)
    rows, columns = args.shape

    image = frame(args.shape, dtype, args.mean)
    encoded = bslz4(image)
    data = cupy.asarray(np.frombuffer(encoded, np.uint8))
    table = cupy.asarray(bslz4_index.block_table(encoded, image.size, dtype.itemsize))
    check = bslz4_gpu.decode(data, args.shape, dtype, 8192, table)
    if not bool(cupy.array_equal(check, cupy.asarray(image))):
        print("DECODED WRONG")
        return 1
    del check
    print(f"# {name} (GPU {args.gpu}), {rows}x{columns} {dtype.str} at mean {args.mean:g} "
          f"(ratio {image.nbytes / len(encoded):.1f}), batches of {args.batch}, "
          f"{args.decode_streams} decode streams, target {args.rate:g} Hz")
    print(f"{'crop':>5} {'decode':>8} {'ePIE':>8} {'to host':>8} {'sum':>8} {'pipeline':>9} "
          f"{'overlap':>7} {'GPUs':>5}  frames/s; overlap: pipeline against one stage after another")
    out = open(args.json, "a") if args.json else None
    for crop in args.crops:
        point = run(args, cupy, cupyx, bslz4_gpu, k_windows, k_measure, k_update, data, table,
                    dtype, crop)
        point.update(gpu=name, shape=list(args.shape), dtype=dtype.str, mean=args.mean,
                     ratio=image.nbytes / len(encoded), batch=args.batch,
                     decode_streams=args.decode_streams, rate=args.rate)
        if out:
            out.write(json.dumps(point) + "\n")
        rates = point["frames_per_second"]
        one_after_another = 1 / sum(1 / rates[k] for k in ("decode", "epie", "to_host"))
        print(f"{crop:>5} {rates['decode']:>8.0f} {rates['epie']:>8.0f} {rates['to_host']:>8.0f} "
              f"{one_after_another:>8.0f} {rates['pipeline']:>9.0f} "
              f"{rates['pipeline'] / one_after_another:>6.2f}x {args.rate / rates['pipeline']:>5.2f}"
              + ("" if point["finite"] else "  NOT FINITE"))
    if out:
        out.close()
    return 0


def run(args, cupy, cupyx, bslz4_gpu, k_windows, k_measure, k_update, data, table, dtype, crop):
    """Frames a second of each stage alone, and of the three overlapping."""
    rows, columns = args.shape
    batch, size = args.batch, crop
    area = size * size
    extent = 4 * size
    top, left = (rows - size) // 2, (columns - size) // 2
    random = np.random.default_rng(3)
    corners = cupy.asarray(random.integers(0, extent - size, (batch, 2)), cupy.int32)
    object_ = cupy.ones((extent, extent), cupy.complex64)
    y, x = np.mgrid[:size, :size] - size / 2
    probe = cupy.asarray(np.exp(-(x**2 + y**2) / (2 * (size / 8) ** 2)).astype(np.complex64))
    step = np.float32(0.9 / float(abs(probe).max() ** 2))
    decoders = [cupy.cuda.Stream(non_blocking=True) for _ in range(args.decode_streams)]
    compute = cupy.cuda.Stream(non_blocking=True)
    copier = cupy.cuda.Stream(non_blocking=True)
    # Two of each buffer: batch N in one while N+1 or N-1 is in the other.
    amplitude = [cupy.empty((batch, size, size), cupy.float32) for _ in range(2)]
    valid = [cupy.empty((batch, size, size), cupy.bool_) for _ in range(2)]
    result = [cupy.empty((batch, size, size), cupy.complex64) for _ in range(2)]
    host = [cupyx.empty_pinned((batch, size, size), cupy.complex64) for _ in range(2)]
    wave = cupy.empty((batch, size, size), cupy.complex64)
    threads = 256
    blocks = (batch * area + threads - 1) // threads

    def decode(n, lane_wait=None):
        """Batch n's amplitudes and masks into buffer n % 2, on the decode streams; an event when done."""
        events = []
        for f in range(batch):
            lane = decoders[f % len(decoders)]
            with lane:
                if lane_wait is not None:
                    lane.wait_event(lane_wait)
                image = bslz4_gpu.decode(data, args.shape, dtype, 8192, table)
                middle = image[top:top + size, left:left + size]
                good = middle < np.uint32(2**31)  # EIGER marks gaps and dead pixels with the top value
                valid[n % 2][f] = good
                cupy.sqrt(cupy.where(good, middle, 0).astype(cupy.float32), out=amplitude[n % 2][f])
        for lane in decoders:
            events.append(lane.record())
        return events

    def epie(n, waits=()):
        with compute:
            for event in waits:
                compute.wait_event(event)
            k_windows((blocks,), (threads,), (object_, np.int32(extent), probe, np.int32(size), corners,
                                             np.int32(batch), wave, result[n % 2]))
            detector = cupy.fft.fft2(wave, axes=(1, 2), norm="ortho")  # one cuFFT of the whole batch
            k_measure((blocks,), (threads,), (detector, amplitude[n % 2], valid[n % 2],
                                             np.int64(batch * area)))
            exit_ = cupy.fft.ifft2(detector, axes=(1, 2), norm="ortho")
            k_update((blocks,), (threads,), (object_.view(cupy.float32), np.int32(extent), probe,
                                             np.int32(size), corners, np.int32(batch), exit_, wave, step))
            return compute.record()

    def to_host(n, waits=()):
        with copier:
            for event in waits:
                copier.wait_event(event)
            result[n % 2].get(stream=copier, out=host[n % 2])
            return copier.record()

    def timed(work):
        cupy.cuda.Device().synchronize()
        start = time.perf_counter()
        work()
        cupy.cuda.Device().synchronize()
        return args.batches * batch / (time.perf_counter() - start)

    decode(0)  # compiles, plans the FFTs and fills the memory pool
    decode(1)
    epie(0)
    to_host(0)
    rates = {
        "decode": timed(lambda: [decode(n) for n in range(args.batches)]),
        "epie": timed(lambda: [epie(n) for n in range(args.batches)]),
        "to_host": timed(lambda: [to_host(n) for n in range(args.batches)]),
    }

    def pipeline():
        decoded, computed, copied = {}, {}, {}
        decoded[0] = decode(0)
        for n in range(args.batches):
            # Batch n+1 decodes while n is computed: into the buffer batch n-1 used, once its ePIE is done.
            if n + 1 < args.batches:
                decoded[n + 1] = decode(n + 1, computed.get(n - 1))
            computed[n] = epie(n, decoded.pop(n) + ([copied[n - 2]] if n - 2 in copied else []))
            if n >= 1:
                copied[n - 1] = to_host(n - 1, [computed[n - 1]])
        copied[args.batches - 1] = to_host(args.batches - 1, [computed[args.batches - 1]])

    rates["pipeline"] = timed(pipeline)
    finite = bool(cupy.isfinite(object_).all())
    return {"crop": crop, "frames_per_second": rates, "finite": finite,
            "result_bytes_per_frame": area * 8}


if __name__ == "__main__":
    sys.exit(main())
