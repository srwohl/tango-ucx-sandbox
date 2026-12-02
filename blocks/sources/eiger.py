"""An EIGER2 detector. It receives DECTRIS Stream V2, decodes the region of interest and publishes it.

Each frame carries its image number and the position of the sample, in micrometres.
"""

import struct
from pathlib import Path

import bitshuffle
import cbor2
import numpy as np
import zmq

import device

MULTI_DIMENSIONAL, COMPRESSED = 40, 56500
PIXELS = {64: np.dtype("u1"), 69: np.dtype("<u2"), 70: np.dtype("<u4")}

socket = zmq.Context().socket(zmq.PULL)
socket.setsockopt(zmq.RCVHWM, 4)


def decode(array):
    """The pixels of a Stream V2 image, which is three nested CBOR tags."""
    if array.tag != MULTI_DIMENSIONAL:
        raise ValueError(f"unknown image encoding {array.tag}")
    shape, pixels = array.value
    dtype = PIXELS[pixels.tag]
    if not isinstance(pixels.value, cbor2.CBORTag):
        return np.frombuffer(pixels.value, dtype).reshape(shape)
    if pixels.value.tag != COMPRESSED:
        raise ValueError(f"unknown pixel encoding {pixels.value.tag}")
    codec, _, data = pixels.value.value
    if codec != "bslz4":
        raise ValueError(f"set the detector's compression to bslz4, not {codec}")
    _, block_bytes = struct.unpack(">QI", data[:12])
    compressed = np.frombuffer(data, np.uint8, offset=12)
    return bitshuffle.decompress_lz4(compressed, tuple(shape), dtype, block_bytes // dtype.itemsize)


def messages(pipe):
    while not pipe.stopping():
        if socket.poll(100):
            yield cbor2.loads(socket.recv())


def publish(pipe, image, fields):
    # The detector waits until a subscriber has joined, so that no frame of the scan is lost.
    while not pipe.stopping():
        try:
            return pipe.publish(image, fields)
        except device.Waiting:
            pass


def series(pipe):
    if not socket.getsockopt(zmq.LAST_ENDPOINT):
        socket.connect(pipe.property("stream"))
    y, x, size = (int(n) for n in pipe.property("roi").split(","))
    path = Path(pipe.property("positions"))
    if not path.exists():
        raise device.Waiting(f"no sample positions in {path} yet")
    positions = np.loadtxt(path, delimiter=",")
    expected, received = None, 0
    for message in messages(pipe):
        if message["type"] == "start":
            expected, received = message["number_of_images"], 0
        elif expected is None:
            continue  # the rest of a series that began before this device did
        elif message["type"] == "image":
            image = decode(message["data"]["threshold_1"])[y:y + size, x:x + size]
            number = message["image_id"]
            px, py = positions[number]
            publish(pipe, image, {"frame": number, "x": px, "y": py})
            received += 1
            device.show(f"image {number + 1} of {expected}, {number + 1 - received} missing")
        elif message["type"] == "end":
            missing = expected - received
            print(f"{received} images" + (f", {missing} MISSING" if missing else ""), flush=True)
            return


device.serve(series, "Eiger")
