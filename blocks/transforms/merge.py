"""Merges several devices back into one stream, in the order of the field `seq`.

Pullers that share work each publish a part of the frames. Their `upstream` is all of them, separated by
commas, as a recipe names a section of several instances. The live view shows which puller each of the
last published frames came from, and how many frames came before their turn and waited here.
"""

import time
from collections import deque

import device


def series(pipe):
    upstreams = pipe.property("upstream").split(",")
    parts = []
    try:
        for upstream in upstreams:
            parts.append(pipe.subscribe(upstream))
        early, next_seq = {}, 0  # frames that came before their turn, by seq, with the part they came from
        order, waited = deque(maxlen=90), 0  # the part of each of the last published frames

        def publish(image, fields, part):
            nonlocal next_seq
            pipe.publish(image, fields)
            order.append(part)
            next_seq += 1

        while not pipe.stopping():
            over = all(part.ended for part in parts)  # before the reads: what ends later can still be read
            arrived = False
            for number, part in enumerate(parts):
                frame = part.read(timeout=0)
                if frame is None:
                    continue
                arrived = True
                image, fields = frame
                if int(fields["seq"]) == next_seq:
                    publish(image, fields, number)
                else:
                    early[int(fields["seq"])] = image.copy(), fields, number  # frees the receive memory
                    waited += 1
            while next_seq in early:
                publish(*early.pop(next_seq))
            if arrived:
                device.show(f"{next_seq} frames in seq order, {waited} came early and waited, {len(early)} waiting now",
                            strip=order, strip_text=f"Last {len(order)} published, by puller")
            else:
                if over:
                    break
                time.sleep(0.001)
        if early:
            print(f"merge: {len(early)} frames after a gap in seq, not published", flush=True)
        print(f"merge: {next_seq} frames in seq order, {waited} came early and waited", flush=True)
    finally:
        for part in parts:
            part.__exit__()


device.serve(series, "Merge")
