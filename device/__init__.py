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
        self._subscription.close()

    def read(self, timeout=0):
        """The next frame as (image, fields), or None if there is none within `timeout` seconds.

        The fields always have `index`, the frame's number in the upstream series, unless the
        upstream device has a field of that name.
        """
        frame = self._subscription.read(timeout)
        if frame is None:
            return None
        memory, record = frame
        record = np.frombuffer(record, self._record)[0]
        fields = {name: record[name] for name in self._record.names if name != "timestamp"}
        return memory.view(self._dtype).reshape(self._shape), fields

    @property
    def ended(self):
        """Whether the series is over. Frames received before that can still be read."""
        return self._subscription.ended()


class Pipe:
    """One series of frames going through a device."""

    def __init__(self, native):
        self._native = native
        self._layout = None

    def property(self, name):
        """The Tango property `name` of this device."""
        return self._native.property(name)

    def stopping(self):
        return self._native.stopping()

    def subscribe(self, upstream):
        """The next series of `upstream`, to read at one's own pace."""
        try:
            # Not tango_ucx.every(). It has its own copy of the library, and two copies in one process
            # overwrite each other's trace file.
            subscription = _device.Subscription(upstream, self._native.budget)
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
                elif frames.ended:
                    return

    def publish(self, image, fields={}):
        """Publishes an image, with named numbers attached. Waits while a subscriber is behind.

        The first call starts the series. All its frames have the same shape, dtype and fields.
        """
        image = np.ascontiguousarray(image)
        fields = {name: value for name, value in fields.items() if name != "index"}
        layout = image.shape, image.dtype, tuple(fields)
        if self._layout is None:
            self._start(layout, fields)
        elif layout != self._layout:
            raise ValueError(f"this series has frames of {self._layout}, not {layout}")
        values = np.array(tuple(fields.values()), self._field_dtype).tobytes() if fields else b""
        if not self._native.publish(image, values):
            raise Stopping

    def _start(self, layout, fields):
        shape, dtype, _ = layout
        self._field_dtype = np.dtype([(name, np.asarray(value).dtype) for name, value in fields.items()])
        text = str(self._field_dtype.descr) if fields else ""
        try:
            self._native.begin(dtype.str, shape, self._field_dtype.itemsize, text)
        except IndexError:
            raise TypeError(f"images of {dtype} cannot be published") from None
        except ValueError as error:
            raise ValueError(f"{dtype} images of shape {shape} cannot be published with this device's "
                             f"budget_mib property. {error}") from None
        except RuntimeError as error:
            raise Waiting(str(error)) from error
        self._layout = layout


_shown = 0


def show(text, points=(), truth=()):
    """Shows a text, and a path of (x, y) points, in this program's box of the live view."""
    global _shown
    directory = os.environ.get("TANGO_UCX_TRACE_DIR")
    if not directory or time.monotonic() < _shown + 0.2:
        return
    _shown = time.monotonic()
    path = Path(directory, f"{os.getpid()}.json")
    content = {"text": text, "points": [(float(x), float(y)) for x, y in points],
               "truth": [(float(x), float(y)) for x, y in truth]}
    path.with_suffix(".new").write_text(json.dumps(content))
    path.with_suffix(".new").replace(path)


def serve(series, class_name):
    """Runs a Tango device server that calls series(pipe) again and again, once per series."""

    def call(native):
        try:
            series(Pipe(native))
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
    sys.exit(_device.serve([Path(sys.argv[0]).stem, *sys.argv[1:]], class_name, call))
