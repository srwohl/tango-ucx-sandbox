"""Finds the beam in every frame and compares it with the fields the camera put in the record."""

import time
from collections import deque

import numpy as np

import device


def centroid(image):
    f = np.maximum(image.astype(np.float32) - 0.2 * image.max(), 0)
    y, x = np.indices(image.shape, sparse=True)
    total = f.sum() or 1
    return (f * x).sum() / total, (f * y).sum() / total


def series(pipe):
    delay = float(pipe.property("delay"))  # extra seconds per frame
    every = int(pipe.property("report"))  # frames between two reports in the terminal
    errors, frames, gaps, last = [], 0, 0, None
    path, truth = deque(maxlen=400), deque(maxlen=400)
    for image, fields in pipe.frames(pipe.property("upstream")):
        x, y = centroid(image)
        if "x" in fields:
            # Binned pixel b covers camera pixels 2b and 2b + 1.
            errors.append(np.hypot(2 * x + 0.5 - fields["x"], 2 * y + 0.5 - fields["y"]))
            truth.append(((fields["x"] - 0.5) / 2, (fields["y"] - 0.5) / 2))
        path.append((x, y))
        number = int(fields.get("frame", fields["index"]))
        gaps += number - (last + 1 if last is not None else 0)
        last = number
        frames += 1
        report = f"{frames} frames, {gaps} gaps, beam at x {x:.1f} y {y:.1f}"
        if errors:
            report += f", RMS error {np.sqrt(np.mean(np.square(errors))):.2f} camera pixels"
        device.show(report, path, truth)
        if frames % every == 0:
            print(report, flush=True)
        time.sleep(delay)


device.serve(series, "Track")
