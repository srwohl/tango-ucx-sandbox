"""Reconstructs the sample while the scan is still arriving, and publishes the picture so far.

The property `dataset` (blocks/datasets.py) gives the geometry. A dataset that scans the same area again
and again, as Cu2O does, continues each scan from the object of the one before; another starts afresh
and, after the scan, refines it from all its frames.
"""

import time

import numpy as np

import device
from epie import Solver

from blocks.datasets import DATASETS

PASSES = 60  # over all frames, after the scan has ended
PERIOD = 0.25  # seconds between pictures
GOOD = 0.005  # the error below which the probe is worth keeping
CHECKED = 200  # frames the error is measured on. All of a scan took seconds, while the next scan waited.


next_scan = None
probe = None  # refined by the last scan. The beam hardly changes between scans.
last = None  # the object of the last scan, which a continuous dataset continues from


def series(pipe):
    global next_scan, probe, last
    dataset = DATASETS[pipe.option("dataset", "nanomax")]
    upstream = pipe.property("upstream")
    scan, next_scan = next_scan or pipe.subscribe(upstream), None
    solver, shown, skipped = None, 0, 0
    with scan:
        # Frames go to the GPU at once. Their receive memory is free again, so the solver does not
        # hold the detector up.
        while not pipe.stopping():
            frame = scan.read(timeout=0 if solver else 0.1)
            if frame is not None:
                image, fields = frame
                solver = solver or Solver(len(image), probe, geometry=dataset.geometry,
                                          start=last if dataset.continuous else None)
                try:
                    solver.add(image, float(fields["x"]), float(fields["y"]), number=int(fields["frame"]))
                except ValueError:
                    skipped += 1  # outside the reconstruction, or not a frame of this geometry
                del frame, image
            elif scan.ended:
                break
            elif solver:
                solver.step()
                shown = show(pipe, solver, shown)
    if solver is None:
        return
    if skipped:
        print(f"solver: {skipped} frames skipped", flush=True)
    if not dataset.continuous:
        solver.restart_with_all_frames()  # forgets the defects of the early, partial object
    # Refines until the next scan has begun. This device has joined it already, so the detector is not
    # waiting for it: the scan's first frames wait in its receive memory.
    for _ in range(PASSES * len(solver.frames)):
        if pipe.stopping() or next_scan:
            break
        solver.step()
        next_scan = waiting_scan(pipe, upstream)
        shown = show(pipe, solver, shown)
    show(pipe, solver, 0)
    checked = np.random.default_rng(0).permutation(len(solver.frames))[:CHECKED]
    error = solver.error([solver.frames[i] for i in checked])
    print(f"{len(solver.frames)} frames, {solver.updates} updates, error {error:.4f}", flush=True)
    if error < GOOD:
        probe = solver.probe
    last = solver.object.copy()


def waiting_scan(pipe, upstream):
    """The detector's next scan, if this device has joined one."""
    try:
        return pipe.subscribe(upstream, timeout=0)
    except device.Waiting:
        return None


def show(pipe, solver, shown):
    now = time.monotonic()
    if now < shown + PERIOD:
        return shown
    device.show(f"{len(solver.frames)} frames, {solver.updates} updates")
    pipe.publish(solver.picture(), {"frames": len(solver.frames), "updates": solver.updates})
    return now


device.serve(series, "PtychoSolver")
