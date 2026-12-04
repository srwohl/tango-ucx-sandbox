"""The front of an EIGER: several ZMQ pullers of its Stream V2 feed one tango-ucx stream.

A detector does not wait. Each puller is a thread that drains its socket at all times into memory, and
the device publishes from there. Images stay compressed and travel as opaque frames. bslz4 is the chunk
format of HDF5's bitshuffle filter, so a writer can store them as they are. Decoding is left to the
devices behind, such as pullers of transforms/bslz4_decode.

A bslz4 image is published indexed: its bytes as they came, zero to three zero bytes, and then a table of
where each of its blocks is, a little-endian uint32 each, counted from the start of the frame. Finding a
block otherwise takes the lengths of all blocks before it, a walk a GPU does slowly; the device walks the
image as it copies it. The property `indexed` = false publishes the bslz4 bytes alone.

DECTRIS hands each message to one of the connected pullers: the images in turn, and the start and the end
of a series to one only. This device puts the series back together. Each frame carries:

    series    the detector's series_id
    frame     the detector's image number
    seq       0, 1, 2 ... in the order published, without gaps. transforms/merge restores this order.
    expected  images in the series
    height, width, bits, codec (0 raw, 1 bslz4, 2 bslz4 indexed)
    table_at  where the table of an indexed frame starts: its bslz4 bytes padded to a multiple of 4. 0 otherwise.

The optional property `limit_mib` is the largest compressed image the device takes. By default it is what
bslz4 can make of incompressible pixels, a little more than the raw image. Real images are much smaller,
and a smaller limit takes less memory. A larger image is not published, and counted as TOO LARGE. An indexed
frame has room beyond it for the padding and the table. A bslz4 image that is not whole is not published,
and counted as MALFORMED.
"""

import queue
import threading
import time

import cbor2
import zmq

import device
from blocks.transforms.bslz4_index import blocks_of

MULTI_DIMENSIONAL, COMPRESSED = 40, 56500
BITS = {64: 8, 69: 16, 70: 32}
LATE = 0.5  # seconds without an image, after the end, before the rest of the series counts as lost

messages = None  # every puller's decoded messages, in the order they arrived
held = []  # the start of a series that came before the last one was over
threads = []


def pull(address, received):
    socket = zmq.Context.instance().socket(zmq.PULL)
    socket.setsockopt(zmq.RCVHWM, 16)
    socket.connect(address)
    while True:
        received.put(cbor2.loads(socket.recv()))  # waits while the queue is full: then the detector drops


def start_pullers(pipe):
    global messages
    if threads:
        return
    messages = queue.Queue(int(pipe.property("queue")))
    for _ in range(int(pipe.property("pullers"))):
        threads.append(threading.Thread(target=pull, args=(pipe.property("stream"), messages), daemon=True))
        threads[-1].start()


def receive(timeout):
    if held:
        return held.pop(0)
    try:
        return messages.get(timeout=timeout)
    except queue.Empty:
        return None


def payload(array):
    """(height, width, bits, codec, bytes) of a Stream V2 image, as it came."""
    if array.tag != MULTI_DIMENSIONAL:
        raise ValueError(f"unknown image encoding {array.tag}")
    (height, width), pixels = array.value
    if not isinstance(pixels.value, cbor2.CBORTag):
        return height, width, BITS[pixels.tag], 0, pixels.value
    if pixels.value.tag != COMPRESSED:
        raise ValueError(f"unknown pixel encoding {pixels.value.tag}")
    codec, _, data = pixels.value.value
    if codec != "bslz4":
        raise ValueError(f"set the detector's compression to bslz4, not {codec}")
    return height, width, BITS[pixels.tag], 1, data


def series(pipe):
    start_pullers(pipe)
    channel = pipe.option("channel", "threshold_1")
    begin = None
    while begin is None and not pipe.stopping():
        message = receive(0.1)
        if message is not None and message["type"] == "start":
            begin = message  # images of a series whose start was missed are dropped
    if begin is None:
        return
    sid, expected = begin["series_id"], begin["number_of_images"]
    height, width = begin["image_size_y"], begin["image_size_x"]
    bits = int(begin["image_dtype"].removeprefix("uint"))
    raw = height * width * bits // 8
    limit = int(float(pipe.option("limit_mib", 0)) * 2**20) or raw + raw // 100 + 4096
    indexed = pipe.option("indexed", "true").lower() not in ("false", "0")
    # The padding and the table of the largest image, of blocks of 8192 bytes as an EIGER makes them.
    table = 3 + 4 * blocks_of(height * width, bits // 8) if indexed else 0
    fields = {"series": sid, "frame": 0, "seq": 0, "expected": expected, "height": height, "width": width,
              "bits": bits, "codec": 1, "table_at": 0}
    pipe.begin_bytes(limit + table, fields)  # waits for the devices behind to join
    seen, large, malformed, ended, first, last = set(), 0, 0, False, None, time.monotonic()
    while not pipe.stopping() and not (ended and len(seen) == expected):
        message = receive(0.1)
        if message is None:
            if ended and time.monotonic() > last + LATE:
                break
            continue
        if message["type"] == "start":
            held.append(message)  # the next series: this one is over
            break
        if message.get("series_id") != sid:
            continue
        if message["type"] == "end":
            ended = True
        elif message["type"] == "image" and message["image_id"] not in seen:
            h, w, b, codec, data = payload(message["data"][channel])
            if len(data) > limit:
                large += 1
                continue
            values = {**fields, "frame": message["image_id"], "seq": len(seen), "codec": codec}
            if codec == 1 and indexed:
                try:
                    pipe.publish_bslz4_indexed(data, bits // 8, {**values, "codec": 2})
                except ValueError as error:
                    malformed += 1
                    if malformed == 1:
                        print(f"image {message['image_id']}: {error}", flush=True)
                    continue
            else:
                pipe.publish_bytes(data, values)
            seen.add(message["image_id"])
            first, last = first or time.monotonic(), time.monotonic()
            device.show(f"series {sid}: {len(seen)} of {expected} images")
    missing = expected - len(seen) - large - malformed
    rate = (len(seen) - 1) / (last - first) if first and last > first else 0
    print(f"{len(seen)} images, {rate:.0f}/s" + (f", {missing} MISSING" if missing else "")
          + (f", {large} TOO LARGE" if large else "") + (f", {malformed} MALFORMED" if malformed else ""), flush=True)


device.serve(series, "EigerStream")
