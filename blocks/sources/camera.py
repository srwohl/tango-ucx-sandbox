"""A simulated camera. Each frame shows a moving beam spot and carries the spot's true position."""

import time

import numpy as np

import device

SIZE, PERIOD = 512, 0.02
pixel = np.arange(SIZE)
random = np.random.default_rng(1)
background = 100 + pixel % 5 + random.integers(0, 8, (SIZE, SIZE))
hot = random.integers(0, SIZE, (2, 40))


def picture(x, y):
    beam = np.outer(np.exp(-((pixel - y) ** 2) / 90), np.exp(-((pixel - x) ** 2) / 350))
    image = (background + 2800 * beam).astype(np.uint16)
    image[hot[0], hot[1]] = 4095
    return image


def series(pipe):
    frames = int(pipe.property("frames"))
    start = time.monotonic()
    for frame in range(frames):
        angle = 2 * np.pi * frame / frames
        x, y = SIZE / 2 + 60 * np.sin(angle), SIZE / 2 + 40 * np.cos(angle)
        pipe.publish(picture(x, y), {"frame": frame, "x": x, "y": y})
        time.sleep(max(0, start + (frame + 1) * PERIOD - time.monotonic()))


device.serve(series, "Camera")
