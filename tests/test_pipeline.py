import json
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import tango

HERE = Path(__file__).parent


@pytest.fixture
def pipeline():
    started = []

    def run(*options):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        process = subprocess.Popen([sys.executable, HERE.parent / "run.py", "--port", str(port), *options],
                                   stdout=subprocess.PIPE, text=True)
        started.append(process)
        return process, port

    yield run
    for process in started:
        process.send_signal(signal.SIGTERM)
        process.wait(30)


def reports(process, count):
    """The next `count` of the tracker's reports, as (frames, gaps, RMS error)."""
    found = []
    limit = threading.Timer(60, process.terminate)
    limit.start()
    for line in process.stdout:
        if match := re.match(r"(\d+) frames, (\d+) gaps, beam at .*, RMS error ([\d.]+)", line):
            found.append((int(match[1]), int(match[2]), float(match[3])))
            if len(found) == count:
                limit.cancel()
                return found
    pytest.fail(f"the pipeline stopped after {found}")


@pytest.mark.parametrize("options", [[], ["--cpp"]], ids=["python", "cpp"])
def test_every_frame_arrives_in_every_series(pipeline, options):
    process, port = pipeline("--set", "camera.frames=50", "--set", "track.report=25", *options)
    found = reports(process, 4)
    assert [frames for frames, _, _ in found] == [25, 50, 25, 50]
    assert all(gaps == 0 and error < 0.1 for _, gaps, error in found)
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=10) as events:
        seen = set()
        while not seen >= {"past", "trace", "state", "image"}:
            line = events.readline().decode()
            if line.startswith("event: "):
                seen.add(line.split()[1])


def test_a_slow_tracker_slows_the_camera_and_loses_nothing(pipeline):
    process, _ = pipeline("--set", "track.delay_ms=60", "--set", "track.report=40")
    tango_host = re.match(r"TANGO_HOST=(\S+)", process.stdout.readline())[1]
    found = reports(process, 2)
    assert all(gaps == 0 and error < 0.1 for _, gaps, error in found)
    # 80 frames at 0.06 s took the tracker 4.8 s. Unhindered, the camera would have published 240 by now.
    camera = tango.DeviceProxy(f"tango://{tango_host}/demo/beam/camera")
    assert 80 <= camera.UcxPublished < 200


def settings_seen(port):
    """The settings of each device, from the live view's first state message that has the camera's."""
    for _ in range(50):  # the view takes a moment to start
        try:
            events = urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=20)
            break
        except urllib.error.URLError:
            time.sleep(0.2)
    with events:
        while True:
            line = events.readline().decode()
            if line.startswith("data: ") and '"settings"' in line:
                devices = json.loads(line[6:]).get("devices", {})
                if "settings" in devices.get("demo/beam/camera", {}):
                    return {name: {s["name"]: s["value"] for s in status.get("settings", [])}
                            for name, status in devices.items()}


def control(port, **body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/control", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(request, timeout=10).status


def test_settings_change_from_the_live_view(pipeline):
    process, port = pipeline()
    tango_host = re.match(r"TANGO_HOST=(\S+)", process.stdout.readline())[1]
    seen = settings_seen(port)
    assert seen["demo/beam/camera"] == {"delay_ms": 0, "fps": 50}
    assert seen["demo/beam/track"] == {"delay_ms": 0}  # a device that only subscribes has its knobs too
    assert control(port, device="demo/beam/camera", name="fps", value=20) == 200
    assert tango.DeviceProxy(f"tango://{tango_host}/demo/beam/camera").fps == 20
    with pytest.raises(urllib.error.HTTPError):
        control(port, device="demo/beam/camera", name="budget_mib", value=1)
