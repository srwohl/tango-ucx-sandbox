"""The live view. It shows the newest image of each device and follows the frames between them.

Images come from `latest` subscriptions, so a slow browser never slows the pipeline.
"""

import base64
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import tango
import tango_ucx

from device.trace import SETUP, Trace

PAGE = Path(__file__).with_name("view.html")
BOXES = json.loads(Path(sys.argv[2]).read_text())
DEVICES = [box["device"] for box in BOXES if box["device"]]  # with images
CONTROLLED = [box["controls"] for box in BOXES if box.get("controls")]  # with settings

RUNNABLE = {box["title"]: box for box in BOXES if box.get("command")}
runs = {}  # title -> the process the view started

lock = threading.Lock()
browsers = []
newest = {}  # the last message of each kind, for a browser that joins later
setup = deque(maxlen=5000)  # the trace events that such a browser needs, from before `recent`
recent = deque()  # the last trace events, which tell it what the rings hold now
RECENT = 40000


def send(kind, data, keep=None):
    message = f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()
    with lock:
        if keep:
            newest[keep] = message
        if kind == "trace":
            recent.extend(data)
            while len(recent) > RECENT:
                event = recent.popleft()
                if event["e"] in SETUP:
                    setup.append(event)
        for browser in browsers:
            try:
                browser.put_nowait(message)
            except queue.Full:
                pass  # a browser that cannot keep up misses messages


def gray(image):
    """The image as at most 256 x 256 bytes."""
    step = max(1, (max(image.shape) + 255) // 256)
    small = image[::step, ::step]
    if small.dtype.kind == "u":
        small = np.where(small == np.iinfo(small.dtype).max, 0, small)  # a detector's gaps
    small = small.astype(np.float32)
    low, high = np.percentile(small, (1, 99.9))
    small = np.clip((small - low) / max(high - low, 1e-6), 0, 1)
    if image.dtype.kind == "u":
        small = np.sqrt(small)  # counts span a wide range
    return (small * 255).astype(np.uint8)


def watch_images(device):
    while True:
        try:
            stream = json.loads(tango.DeviceProxy(device).UcxStream)
            if not stream["shape"]:
                time.sleep(1)  # opaque frames, such as compressed images, are not shown
                continue
            budget = max(1 << 20, 4 * 8 * math.prod(stream["shape"]))  # at least four images
            with tango_ucx.latest(device, budget=budget, max_rate=10) as subscription:
                for batch in subscription:
                    small, shape = gray(batch.array[-1]), batch.array.shape[1:]
                    index = int(batch.records["index"][-1])
                    del batch
                    send("image", {"device": device, "w": small.shape[1], "h": small.shape[0], "shape": shape,
                                   "index": index, "data": base64.b64encode(small).decode()}, keep=device)
        except (tango.DevFailed, tango_ucx.Failed, RuntimeError, AttributeError, KeyError, ValueError):
            pass  # no device yet, or between two series
        time.sleep(0.2)


def watch_trace(directory):
    trace = Trace(directory)
    while True:
        if events := trace.poll():
            send("trace", events)
        time.sleep(0.05)


def watch_devices(directory):
    """Reads each device's state from Tango, and what the programs show."""
    proxies = {}
    while True:
        state = {"devices": {}, "shown": {}}
        for device in dict.fromkeys(DEVICES + CONTROLLED):
            status = state["devices"][device] = {}
            try:
                proxy = proxies.setdefault(device, None) or tango.DeviceProxy(device)
                proxies[device] = proxy
                names = {name.lower(): name for name in proxy.get_attribute_list()}
                if "settings" in names:
                    status["settings"] = json.loads(proxy.Settings)
                stream = json.loads(proxy.UcxStream)
                status["instance"], status["opaque"] = str(stream["instance_id"]), not stream["shape"]
                if "ucxpublished" in names:
                    status["published"] = int(proxy.UcxPublished)
                elif "ucx_health" in names:
                    status["published"] = json.loads(proxy.ucx_health).get("published")
            except (tango.DevFailed, AttributeError, KeyError, ValueError) as error:
                status["problem"] = str(error.args[0].desc if isinstance(error, tango.DevFailed) else error)[:120]
        for path in Path(directory).glob("*.json"):
            try:
                state["shown"][path.stem] = json.loads(path.read_text())
            except (OSError, ValueError):
                pass
        state["runs"] = {title: "running" if p.poll() is None else "finished" if p.returncode == 0
                         else f"failed, exit code {p.returncode}" for title, p in runs.items()}
        send("state", state, keep="state")
        time.sleep(0.3)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            page = PAGE.read_text().replace("BOXES_JSON", json.dumps(BOXES).replace("<", "\\u003c"))
            self.reply(page.encode(), "text/html; charset=utf-8")
        elif self.path == "/events":
            self.stream()
        else:
            self.send_error(404)

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        browser = queue.Queue(500)
        with lock:
            first = [f"event: past\ndata: {json.dumps([*setup, *recent])}\n\n".encode(), *newest.values()]
            browsers.append(browser)
        try:
            for message in first:
                self.wfile.write(message)
            while True:
                self.wfile.write(browser.get())
        except OSError:
            pass  # the browser has gone
        finally:
            with lock:
                browsers.remove(browser)

    def do_POST(self):
        """Changes a setting of a device, or runs a program. The JSON type keeps other web sites from doing so."""
        try:
            if self.headers.get("Content-Type") != "application/json":
                raise ValueError("not JSON")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/run":
                self.run(body)
                return
            if body["device"] not in CONTROLLED:
                raise ValueError("unknown device")
            proxy = tango.DeviceProxy(body["device"])
            if body["name"] not in {s["name"] for s in json.loads(proxy.Settings)}:
                raise ValueError("unknown setting")
            proxy.write_attribute(body["name"], float(body["value"]))
            self.reply(b"{}", "application/json")
        except (tango.DevFailed, KeyError, TypeError, ValueError) as error:
            self.send_error(400, type(error).__name__)

    def run(self, body):
        """Runs a program of the recipe again, with its numeric options as the body gives them."""
        box = RUNNABLE[body["program"]]
        if body["program"] in runs and runs[body["program"]].poll() is None:
            self.send_error(409, "still running")
            return
        options = dict(box["options"])
        for name, value in body.get("options", {}).items():
            if name not in options or isinstance(options[name], (str, bool)):
                raise ValueError(f"{name} cannot be changed")
            options[name] = type(options[name])(value)
        arguments = [text for name, v in options.items() for text in (f"--{name.replace('_', '-')}", str(v))]
        log = open(Path(sys.argv[2]).parent / f"{body['program']}-again.log", "a")
        runs[body["program"]] = subprocess.Popen([*box["command"], *arguments], stdout=log, stderr=log)
        self.reply(b"{}", "application/json")

    def reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    directory = os.environ["TANGO_UCX_TRACE_DIR"]
    for name in DEVICES:
        threading.Thread(target=watch_images, args=(name,), daemon=True).start()
    threading.Thread(target=watch_trace, args=(directory,), daemon=True).start()
    threading.Thread(target=watch_devices, args=(directory,), daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
