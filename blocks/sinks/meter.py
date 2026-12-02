"""Counts the frames of each series, checks their order and measures their rate.

The order is that of the field `seq` where the frames have one, else of their index upstream. At the
end of a series it reports: "meter: 500 frames, 0 out of order, 198 frames/s".
"""

import time

import device


def series(pipe):
    frames, disorder, last, first, now = 0, 0, None, None, None
    for _, fields in pipe.frames(pipe.property("upstream")):
        now = time.monotonic()
        first = first or now
        seq = int(fields.get("seq", fields["index"]))
        disorder += last is not None and seq != last + 1
        last, frames = seq, frames + 1
        device.show(f"{frames} frames, {disorder} out of order")
    if frames:
        rate = (frames - 1) / (now - first) if now > first else 0
        print(f"meter: {frames} frames, {disorder} out of order, {rate:.0f} frames/s", flush=True)


device.serve(series, "Meter")
