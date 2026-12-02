"""Opaque test frames. Frame n is LENGTHS[n % len(LENGTHS)] bytes long, and every byte is (n * 17 + 3) & 255.

The lengths exercise a single byte, small messages, large ones and the wrap of the ring. sinks/check verifies them.
"""

import time

import numpy as np

import device


def pattern(frame, length):
    return np.full(length, (frame * 17 + 3) & 255, np.uint8)


def series(pipe):
    frames = int(pipe.property("frames"))
    lengths = [int(n) for n in pipe.property("lengths").split(",")]
    due = time.monotonic()
    for frame in range(frames):
        length = lengths[frame % len(lengths)]
        pipe.publish_bytes(pattern(frame, length), {"frame": frame, "length": length}, limit=max(lengths))
        due = max(due + 1 / pipe.setting("fps"), time.monotonic())
        time.sleep(max(0, due - time.monotonic()))


device.serve(series, "Pattern", settings={"fps": (100, 1, 2000, "frames per second")})
