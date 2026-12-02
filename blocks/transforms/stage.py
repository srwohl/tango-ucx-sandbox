"""A processing stage. It transforms every frame of the upstream device and publishes the result.

The transforms work on NumPy or CuPy arrays alike. With the property memory = "cuda:0" the frames arrive
in GPU memory, are transformed there and published from there.
"""

import device


def correct(image):
    """Subtracts each column's dark level and replaces hot pixels.

    The dark level is the median of the top 32 rows, which the beam never reaches. A hot pixel
    stands 400 counts above all four of its neighbours.
    """
    xp = device.array_module(image)
    signal = image.astype(xp.float32) - xp.median(image[:32], axis=0).astype(xp.float32)
    padded = xp.pad(signal, 1, mode="reflect")
    above, below, left, right = padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]
    highest = xp.maximum(xp.maximum(above, below), xp.maximum(left, right))
    hot = signal > highest + 400
    signal = xp.where(hot, (above + below + left + right) / 4, signal)
    return xp.clip(signal, 0, 65535).astype(xp.uint16)


def bin(image):
    """Sums 2 x 2 blocks."""
    height, width = image.shape
    xp = device.array_module(image)
    blocks = image.reshape(height // 2, 2, width // 2, 2)
    return xp.minimum(blocks.sum(axis=(1, 3)), 65535).astype(xp.uint16)


TRANSFORMS = {"correct": correct, "bin": bin}


def series(pipe):
    transform = TRANSFORMS[pipe.property("transform")]
    for image, fields in pipe.frames(pipe.property("upstream")):
        pipe.publish(transform(image), fields)


device.serve(series, "Stage")
