"""Finds the beam in every frame and compares it with the fields the camera put in the record."""

import argparse
import time
from collections import deque

import numpy as np
import tango
import tango_ucx

import device as live


def centroid(image):
    f = np.maximum(image.astype(np.float32) - 0.2 * image.max(), 0)
    y, x = np.indices(image.shape, sparse=True)
    total = f.sum() or 1
    return (f * x).sum() / total, (f * y).sum() / total


def track(device, budget, delay):
    errors, frames, gaps, last = [], 0, 0, None
    path, truth = deque(maxlen=400), deque(maxlen=400)
    with tango_ucx.every(device, budget=budget) as subscription:
        for batch in subscription:
            for image, record in zip(batch.array, batch.records):
                names = record.dtype.names
                x, y = centroid(image)
                if "x" in names:
                    # Binned pixel b covers camera pixels 2b and 2b + 1.
                    errors.append(np.hypot(2 * x + 0.5 - record["x"], 2 * y + 0.5 - record["y"]))
                    truth.append(((record["x"] - 0.5) / 2, (record["y"] - 0.5) / 2))
                path.append((x, y))
                number = int(record["frame"] if "frame" in names else record["index"])
                gaps += number - (last + 1 if last is not None else 0)
                last = number
                frames += 1
                report = f"{frames} frames, {gaps} gaps, beam at x {x:.1f} y {y:.1f}"
                if errors:
                    report += f", RMS error {np.sqrt(np.mean(np.square(errors))):.2f} camera pixels"
                live.show(report, path, truth)
                if frames % 100 == 0:
                    print(report, flush=True)
                time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("--budget", default="2MiB", help="receive memory")
    parser.add_argument("--delay", type=float, default=0, help="extra seconds per frame")
    args = parser.parse_args()
    while True:
        try:
            track(args.device, args.budget, args.delay)
        except (tango.DevFailed, tango_ucx.Failed, RuntimeError):
            pass  # between two series, subscribing raises RuntimeError
        time.sleep(0.1)


if __name__ == "__main__":
    main()
