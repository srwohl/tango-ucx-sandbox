"""A simulated camera. Each frame shows a moving beam spot and carries the spot's true position."""

import time

import numpy as np

import device

SIZE = 512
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
    due = time.monotonic()
    for frame in range(frames):
        angle = 2 * np.pi * frame / frames
        x, y = SIZE / 2 + 60 * np.sin(angle), SIZE / 2 + 40 * np.cos(angle)
        pipe.publish(picture(x, y), {"frame": frame, "x": x, "y": y})
        # A camera that was held up does not catch up: it goes on at its rate from now.
        due = max(due + 1 / pipe.setting("fps"), time.monotonic())
        time.sleep(max(0, due - time.monotonic()))


device.serve(series, "Camera", settings={"fps": (50, 1, 200, "frames per second")})
