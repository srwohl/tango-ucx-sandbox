"""Reconstructs the sample while the scan is still arriving, and publishes the picture so far."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import device
from epie import Solver

PASSES = 60  # over all frames, after the scan has ended
PERIOD = 0.25  # seconds between pictures
GOOD = 0.005  # the error below which the probe is worth keeping


next_scan = None
probe = None  # refined by the last scan. The beam hardly changes between scans.


def series(pipe):
    global next_scan, probe
    scan, next_scan = next_scan or pipe.subscribe(pipe.property("upstream")), None
    solver, shown = None, 0
    with scan:
        # Frames go to the GPU at once. Their receive memory is free again, so the solver does not
        # hold the detector up.
        while not pipe.stopping():
            frame = scan.read(timeout=0 if solver else 0.1)
            if frame is not None:
                image, fields = frame
                solver = solver or Solver(len(image), probe)
                solver.add(image, fields["x"], fields["y"])
                del frame, image
            elif scan.ended:
                break
            elif solver:
                solver.step()
                shown = show(pipe, solver, shown)
    if solver is None:
        return
    solver.restart()
    for _ in range(PASSES * len(solver.frames)):
        if pipe.stopping() or next_scan:
            break
        solver.step()
        if time.monotonic() >= shown + PERIOD:
            next_scan = waiting_scan(pipe)
        shown = show(pipe, solver, shown)
    show(pipe, solver, 0)
    error = solver.error()
    print(f"{len(solver.frames)} frames, {solver.updates} updates, error {error:.4f}", flush=True)
    if error < GOOD:
        probe = solver.probe


def waiting_scan(pipe):
    """The detector's next scan, if one is waiting for this solver."""
    try:
        return pipe.subscribe(pipe.property("upstream"))
    except device.Waiting:
        return None


def show(pipe, solver, shown):
    now = time.monotonic()
    if now < shown + PERIOD:
        return shown
    device.show(f"{len(solver.frames)} frames, {solver.updates} updates")
    pipe.publish(solver.picture(), {"frames": len(solver.frames), "updates": solver.updates})
    return now


device.serve(series, "Solver")
