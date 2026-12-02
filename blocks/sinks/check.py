"""Verifies the frames of sources/pattern and reports, at the end of each series, what it received.

As one of several pullers it receives a share of the frames. The report names its frames, so that the
shares can be checked to add up: "check: 20 frames, 0 wrong, frames 0-3,12-15,24-27".
"""

import device


def ranges(numbers):
    """1,2,3,7,8 as "1-3,7-8"."""
    runs = []
    for n in sorted(numbers):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in runs)


def series(pipe):
    received, wrong = [], 0
    for data, fields in pipe.frames(pipe.property("upstream")):
        frame, length = int(fields["frame"]), int(fields["length"])
        if len(data) != length or bool((data != (frame * 17 + 3) & 255).any()):  # host or GPU memory
            wrong += 1
        received.append(frame)
        device.show(f"{len(received)} frames, {wrong} wrong")
    if received:
        print(f"check: {len(received)} frames, {wrong} wrong, frames {ranges(received)}", flush=True)


device.serve(series, "Check")
