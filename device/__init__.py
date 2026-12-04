"""Tango devices that receive and publish frames, written in Python."""

import ast
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# The compiled part is in the build of the active Pixi environment.
__path__.append(str(Path(__file__).parent.parent / "build" / os.environ.get("PIXI_ENVIRONMENT_NAME", "default") / "python"))
from . import _device  # noqa: E402


def array_module(array):
    """numpy for an array in host memory, cupy for one in GPU memory. Code that uses it runs on either."""
    if type(array).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


def _on_gpu(array):
    return type(array).__module__.startswith("cupy")


class Waiting(Exception):
    """The upstream device or a subscriber is not there yet. The series is tried again."""


class Stopping(Exception):
    """The device is shutting down."""


class Frames:
    """The frames of one series of another device."""

    def __init__(self, subscription):
        self._subscription = subscription
        self._dtype, self._shape, _, fields = subscription.description()
        self._record = np.dtype([("index", "<u8"), ("timestamp", "<u8"), *ast.literal_eval(fields or "[]")])

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        if self._subscription.ended() and self._subscription.outcome() != "end":
            print(f"series {self._subscription.number}: {self._subscription.outcome()}", flush=True)
        self._subscription.close()

    @property
    def number(self):
        """The series' number, counted by the upstream device from 1."""
        return self._subscription.number

    def read(self, timeout=0):
        """The next frame as (image, fields), or None if there is none within `timeout` seconds.

        The fields always have `index`, the frame's number in the upstream series, unless the
        upstream device has a field of that name.
        """
        frame = self._subscription.read(timeout)
        if frame is None:
            return None
        if len(frame) == 4:
            memory, record = _gpu_bytes(*frame), frame[2]
        else:
            memory, record = frame
        record = np.frombuffer(record, self._record)[0]
        fields = {name: record[name] for name in self._record.names if name != "timestamp"}
        if self._dtype == "bytes":
            return memory, fields  # an opaque frame: its bytes, as long as the frame
        return memory.view(self._dtype).reshape(self._shape), fields

    @property
    def ended(self):
        """Whether the series is over. Frames received before that can still be read."""
        return self._subscription.ended()


def _gpu_bytes(pointer, size, _, owner):
    """Receive memory on the GPU as a CuPy byte array that keeps `owner`, and so the memory, alive."""
    import cupy

    memory = cupy.cuda.UnownedMemory(pointer, size, owner)
    return cupy.ndarray((size,), cupy.uint8, cupy.cuda.MemoryPointer(memory, 0))


class Pipe:
    """One series of frames going through a device."""

    def __init__(self, native):
        self._native = native
        self._layout = None
        self._delivery = None
        if native.gpu >= 0:
            import cupy

            cupy.cuda.Device(native.gpu).use()

    @property
    def memory(self):
        """Where this device receives and publishes: "host" or "cuda:N", its property `memory`."""
        return f"cuda:{self._native.gpu}" if self._native.gpu >= 0 else "host"

    @property
    def name(self):
        """The Tango name of this device, such as demo/eiger/write-0."""
        return self._native.name

    def property(self, name):
        """The Tango property `name` of this device."""
        return self._native.property(name)

    def setting(self, name):
        """The current value of a setting this device declared to serve(), or of delay_ms.

        A setting can change while the device runs: read it again for each frame.
        """
        return self._native.setting(name)

    def option(self, name, default):
        """The Tango property `name` of this device, or `default` when it is not set."""
        try:
            return self._native.property(name)
        except RuntimeError:
            return default

    def stopping(self):
        return self._native.stopping()

    def subscribe(self, upstream, timeout=0.5):
        """The next series of `upstream`, to read at one's own pace. Waiting if there is none within
        `timeout` seconds; 0 only looks.

        The device follows `upstream`: it joins each series as it begins, even while it still works on
        the last one, and keeps it until asked. The device properties `delivery` (every, latest or
        pull; every by default) and `range` (frames at each turn of a puller, 1 by default) choose how.
        A recipe sets them, not the block.
        """
        if self._delivery is None:  # device properties: each read asks the database
            self._delivery = self.option("delivery", "every"), int(self.option("range", 1))
        delivery, range = self._delivery
        try:
            # Not tango_ucx.every(). It has its own copy of the library, and two copies in one process
            # overwrite each other's trace file.
            subscription = _device.Subscription(self._native, upstream, delivery, range, timeout)
        except RuntimeError as error:
            raise Waiting(f"cannot subscribe to {upstream}: {error}") from error
        return Frames(subscription)

    def frames(self, upstream):
        """Every frame of the next series of `upstream`, in order, as (image, fields).

        The image is a read-only view of receive memory. Copy it to keep it after the next frame.
        """
        with self.subscribe(upstream) as frames:
            while not self.stopping():
                frame = frames.read(timeout=0.1)
                if frame is not None:
                    yield frame
                    if self._layout is None:
                        _wait(self, self.setting("delay_ms") / 1000)  # it publishes nothing: publish() has no delay
                elif frames.ended:
                    return

    def publish(self, image, fields={}):
        """Publishes an image, with named numbers attached. Waits while a subscriber is behind.

        The first call starts the series. All its frames have the same shape, dtype and fields.
        The image may be a NumPy or a CuPy array, whatever the memory of the device.
        """
        gpu = self._native.gpu >= 0
        if gpu:
            import cupy

            image = cupy.ascontiguousarray(cupy.asarray(image))  # uploads a NumPy array
        else:
            image = np.ascontiguousarray(image.get() if _on_gpu(image) else image)
        fields = {name: value for name, value in fields.items() if name != "index"}
        layout = image.shape, image.dtype, tuple(fields)
        if self._layout is None:
            self._start(layout, fields)
        elif layout != self._layout:
            raise ValueError(f"this series has frames of {self._layout}, not {layout}")
        values = np.array(tuple(fields.values()), self._field_dtype).tobytes() if fields else b""
        if gpu:
            slot = self._native.gpu_slot()
            if slot is None:
                raise Stopping
            # On the default stream, which the slot's publication waits for.
            cupy.cuda.runtime.memcpyAsync(slot.pointer, image.data.ptr, slot.bytes,
                                          cupy.cuda.runtime.memcpyDeviceToDevice, 0)
            slot.publish(values)
        elif not self._native.publish(image, values):
            raise Stopping

    def publish_bytes(self, data, fields={}, limit=None):
        """Publishes an opaque frame: bytes of any length up to `limit`, such as a compressed image.

        The first call starts the series and must give `limit`. All its frames have the same fields.
        """
        gpu = self._native.gpu >= 0
        data = np.frombuffer(data, np.uint8) if isinstance(data, (bytes, bytearray, memoryview)) else data
        if gpu:
            import cupy

            data = cupy.ascontiguousarray(cupy.asarray(data))  # uploads host bytes
        else:
            data = np.ascontiguousarray(data.get() if _on_gpu(data) else data)
        fields = {name: value for name, value in fields.items() if name != "index"}
        if self._layout is None:
            if not limit:
                raise ValueError("the first opaque frame of a series must give the limit of its frames")
            self.begin_bytes(limit, fields)
        if self._layout[1] != "bytes" or self._layout[2] != tuple(fields):
            raise ValueError(f"this series has frames of {self._layout}, not opaque frames with {tuple(fields)}")
        if data.nbytes > self._limit:
            raise ValueError(f"a frame of {data.nbytes} bytes is longer than this series' {self._limit}")
        values = np.array(tuple(fields.values()), self._field_dtype).tobytes() if fields else b""
        if gpu:
            slot = self._native.gpu_slot(data.nbytes)
            if slot is None:
                raise Stopping
            cupy.cuda.runtime.memcpyAsync(slot.pointer, data.data.ptr, data.nbytes,
                                          cupy.cuda.runtime.memcpyDeviceToDevice, 0)
            slot.publish(values)
        elif not self._native.publish_bytes(data, values):
            raise Stopping

    def publish_bslz4_indexed(self, data, itemsize, fields={}, limit=None):
        """Publishes a bslz4 image as an opaque frame with the table of its blocks after it: its bytes, zero
        to three zero bytes so that the table starts at a multiple of 4, then where each block's 4-byte
        length is, from the start of the frame, as a little-endian uint32 each. The field `table_at` is set
        to where the table starts. A malformed image raises ValueError, and nothing is published.

        As publish_bytes otherwise. `limit` must leave room for the padding and the table.
        """
        gpu = self._native.gpu >= 0
        data = np.frombuffer(data, np.uint8) if isinstance(data, (bytes, bytearray, memoryview)) else data
        data = np.ascontiguousarray(data.get() if _on_gpu(data) else data)  # the table is made in host memory
        table_at = (data.nbytes + 3) // 4 * 4
        fields = {name: value for name, value in {**fields, "table_at": table_at}.items() if name != "index"}
        if self._layout is None:
            if not limit:
                raise ValueError("the first opaque frame of a series must give the limit of its frames")
            self.begin_bytes(limit, fields)
        if self._layout[1] != "bytes" or self._layout[2] != tuple(fields):
            raise ValueError(f"this series has frames of {self._layout}, not opaque frames with {tuple(fields)}")
        if table_at > self._limit:
            raise ValueError(f"a frame of {table_at} bytes and a table is longer than this series' {self._limit}")
        values = np.array(tuple(fields.values()), self._field_dtype).tobytes() if fields else b""
        if gpu:
            import cupy

            table = _device.bslz4_table(data, itemsize)
            frame = np.zeros(table_at + table.nbytes, np.uint8)
            frame[:data.nbytes], frame[table_at:] = data.reshape(-1).view(np.uint8), table.view(np.uint8)
            if frame.nbytes > self._limit:
                raise ValueError(f"a frame of {frame.nbytes} bytes is longer than this series' {self._limit}")
            frame = cupy.asarray(frame)
            slot = self._native.gpu_slot(frame.nbytes)
            if slot is None:
                raise Stopping
            cupy.cuda.runtime.memcpyAsync(slot.pointer, frame.data.ptr, frame.nbytes,
                                          cupy.cuda.runtime.memcpyDeviceToDevice, 0)
            slot.publish(values)
        elif not self._native.publish_bslz4_indexed(data, values, itemsize):
            raise Stopping

    def begin_bytes(self, limit, fields={}):
        """Starts an opaque series before its first frame, once its subscribers have joined.

        `fields` is an example of the fields of every frame: their names and types count, not their values.
        """
        fields = {name: value for name, value in fields.items() if name != "index"}
        self._start(((), "bytes", tuple(fields)), fields, limit)

    def _start(self, layout, fields, limit=0):
        shape, dtype, _ = layout
        self._limit = limit
        self._field_dtype = np.dtype([(name, np.asarray(value).dtype) for name, value in fields.items()])
        text = str(self._field_dtype.descr) if fields else ""
        try:
            self._native.begin(dtype if dtype == "bytes" else dtype.str, shape, self._field_dtype.itemsize, text, limit)
        except IndexError:
            raise TypeError(f"images of {dtype} cannot be published") from None
        except ValueError as error:
            raise ValueError(f"{dtype} images of shape {shape} cannot be published with this device's "
                             f"budget_mib property. {error}") from None
        except RuntimeError as error:
            raise Waiting(str(error)) from error
        self._layout = layout


_shown = 0
_skipped = None  # the last content that came too soon after the one before


def show(text, points=(), truth=(), dots=False, strip=(), strip_text=""):
    """Shows a text, and a path of (x, y) points, in this program's box of the live view. With `dots`,
    the points are drawn one by one, coloured from the first to the last, as for the positions of a scan;
    `truth` are then all of the scan's positions, drawn faint, and the last point is marked as the newest.

    `strip` is a row of small numbers, each drawn as a cell in the colour of that upstream device, the
    first of the property `upstream` being 0: which puller each frame came from. `strip_text` is its caption.

    At most five times a second. What comes sooner is kept, and shown when the series ends, so that a
    box ends on the last word, such as the final count.
    """
    global _shown, _skipped
    directory = os.environ.get("TANGO_UCX_TRACE_DIR")
    if not directory:
        return
    content = {"text": text, "points": [(float(x), float(y)) for x, y in points],
               "truth": [(float(x), float(y)) for x, y in truth], "dots": bool(dots),
               "strip": [int(n) for n in strip], "strip_text": strip_text}
    if time.monotonic() < _shown + 0.2:
        _skipped = content
        return
    _write(directory, content)


def _write(directory, content):
    global _shown, _skipped
    _shown, _skipped = time.monotonic(), None
    path = Path(directory, f"{os.getpid()}.json")
    path.with_suffix(".new").write_text(json.dumps(content))
    path.with_suffix(".new").replace(path)


def _show_skipped():
    if _skipped is not None and os.environ.get("TANGO_UCX_TRACE_DIR"):
        _write(os.environ["TANGO_UCX_TRACE_DIR"], _skipped)


def _wait(pipe, seconds):
    end = time.monotonic() + seconds
    while not pipe.stopping() and time.monotonic() < end:
        time.sleep(min(0.05, end - time.monotonic()))


def serve(series, class_name, settings={}):
    """Runs a Tango device server that calls series(pipe) again and again, once per series.

    `settings` are numbers the device lets change while it runs, each name to (first value, lowest,
    highest, description). They appear in the live view. A device property of a setting's name, as a
    recipe sets it, overrides the first value. Every device also has delay_ms, the extra time per frame.
    """

    def call(native):
        try:
            series(Pipe(native))
            _show_skipped()
        except Waiting as error:
            return str(error)
        except Stopping:
            pass
        except BaseException:
            # A mistake in series. Stop the server so that it is noticed.
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        return ""

    # The server is named after its program file, as the launcher registers it.
    declared = [(name, float(first), float(low), float(high), text)
                for name, (first, low, high, text) in settings.items()]
    sys.exit(_device.serve([Path(sys.argv[0]).stem, *sys.argv[1:]], class_name, call, declared))
