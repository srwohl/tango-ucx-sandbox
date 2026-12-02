"""Merges several devices back into one stream, in the order of the field `seq`.

Pullers that share work each publish a part of the frames. Their `upstream` is all of them, separated by
commas, as a recipe names a section of several instances.
"""

import time

import device


def series(pipe):
    upstreams = pipe.property("upstream").split(",")
    parts = []
    try:
        for upstream in upstreams:
            parts.append(pipe.subscribe(upstream))
        early, next_seq = {}, 0  # frames that came before their turn, by seq
        while not pipe.stopping():
            over = all(part.ended for part in parts)  # before the reads: what ends later can still be read
            arrived = False
            for part in parts:
                frame = part.read(timeout=0)
                if frame is None:
                    continue
                arrived = True
                image, fields = frame
                if int(fields["seq"]) == next_seq:
                    pipe.publish(image, fields)
                    next_seq += 1
                else:
                    early[int(fields["seq"])] = image.copy(), fields  # frees the receive memory
            while next_seq in early:
                pipe.publish(*early.pop(next_seq))
                next_seq += 1
            if not arrived:
                if over:
                    break
                time.sleep(0.001)
        if early:
            print(f"merge: {len(early)} frames after a gap in seq, not published", flush=True)
    finally:
        for part in parts:
            part.__exit__()


device.serve(series, "Merge")
