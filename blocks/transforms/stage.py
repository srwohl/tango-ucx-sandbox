"""A processing stage. It transforms every frame of the upstream device and publishes the result."""

import numpy as np

import device


def correct(image):
    """Subtracts each column's dark level and replaces hot pixels.

    The dark level is the median of the top 32 rows, which the beam never reaches. A hot pixel
    stands 400 counts above all four of its neighbours.
    """
    signal = image.astype(np.float32) - np.median(image[:32], axis=0).astype(np.float32)
    padded = np.pad(signal, 1, mode="reflect")
    above, below, left, right = padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]
    highest = np.maximum(np.maximum(above, below), np.maximum(left, right))
    y, x = np.nonzero(signal > highest + 400)
    signal[y, x] = (above[y, x] + below[y, x] + left[y, x] + right[y, x]) / 4
    return np.clip(signal, 0, 65535).astype(np.uint16)


def bin(image):
    """Sums 2 x 2 blocks."""
    height, width = image.shape
    blocks = image.reshape(height // 2, 2, width // 2, 2)
    return np.minimum(blocks.sum(axis=(1, 3)), 65535).astype(np.uint16)


TRANSFORMS = {"correct": correct, "bin": bin}


def series(pipe):
    transform = TRANSFORMS[pipe.property("transform")]
    for image, fields in pipe.frames(pipe.property("upstream")):
        pipe.publish(transform(image), fields)


device.serve(series, "Stage")
