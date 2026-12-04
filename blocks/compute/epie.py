"""Ptychography by ePIE (Maiden and Rodenburg, 2009). Runs on the GPU if CuPy finds one."""

import contextlib
import os
import sys
from collections import deque
from dataclasses import dataclass

import numpy as np

# CuPy looks for the CUDA headers here. An activated environment sets it.
os.environ.setdefault("CUDA_PATH", f"{sys.prefix}/targets/x86_64-linux")
try:
    import cupy as xp

    xp.cuda.runtime.getDeviceCount()
except Exception:  # no CuPy, or no GPU
    xp = np

from blocks.datasets import NANOMAX

PROBE_FROM = 60  # frames. Refining the probe earlier makes it diverge.


def own_stream():
    """A context in which the GPU work of this thread does not queue behind that of another thread.

    Data passed between threads with different streams must be finished() by the thread that made it.
    """
    return contextlib.nullcontext() if xp is np else xp.cuda.Stream(non_blocking=True)


def finished():
    """Waits until the GPU has done all the work this thread gave it."""
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


@dataclass(frozen=True)
class Frame:
    number: int
    position: tuple[float, float]
    corner: tuple[int, int]
    amplitude: xp.ndarray
    valid: xp.ndarray


class Solver:
    def __init__(self, size, probe=None, *, geometry=NANOMAX.geometry, start=None):
        """`probe` is a probe refined earlier. Without it, the solver starts from the optics.

        `start` is the object of an earlier scan of the same area, which this one continues from.
        """
        self.size = size
        self.geometry = geometry
        self.pixel = geometry.wavelength * geometry.distance / (size * geometry.pixel)  # of the object, in metres
        self.extent = size + 2 * int(geometry.scan_radius / self.pixel) + 4
        self.seeded_probe = probe is not None
        self.probe = None if probe is None else probe.copy()
        self.frames = []
        self.pending = deque()
        self.queue = deque()
        self.updates = 0
        self.probe_updates = 0
        self.random = np.random.default_rng(1)
        self.restart()
        if start is not None:
            self.object = start.copy()

    def restart(self):
        """Reset the object estimate and keep the probe."""
        self.object = xp.ones((self.extent, self.extent), xp.complex64)

    def restart_with_all_frames(self):
        """Start a flat object and revisit all acquired frames in a fresh order."""
        self.restart()
        self.pending = deque(self.random.permutation(len(self.frames)))
        self.queue.clear()

    @property
    def frames_used(self):
        return len(self.frames) - len(self.pending)

    def add(self, image, x, y, *, number=None):
        if image.shape != (self.size, self.size):
            raise ValueError(f"expected a {self.size} by {self.size} diffraction image")
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError(f"invalid position ({x}, {y})")
        row = round((self.geometry.scan_radius - y * 1e-6) / self.pixel)
        column = round((self.geometry.scan_radius + x * 1e-6) / self.pixel)
        limit = self.extent - self.size
        if not (0 <= row <= limit and 0 <= column <= limit):
            raise ValueError(f"position ({x}, {y}) is outside the reconstruction grid")

        # The detector is mounted upside down, and the sample moves against the beam in y.
        # In host or GPU memory. The work is done where the solver works, without a copy back.
        image = xp.asarray(image)[::-1]
        valid = image < 2**31
        amplitude = xp.sqrt(xp.where(valid, image, 0)).astype(xp.float32)
        index = len(self.frames)
        self.frames.append(Frame(
            index if number is None else number,
            (x, y),
            (row, column),
            xp.fft.ifftshift(amplitude),
            xp.fft.ifftshift(valid),
        ))
        self.pending.append(index)
        if self.probe is None:
            self.probe = self._first_probe()

    def _first_probe(self):
        g = self.geometry
        f = xp.fft.fftfreq(self.size, self.pixel)
        fy, fx = xp.meshgrid(f, f, indexing="ij")
        if g.aperture is None:
            # The optics are not known well enough. The bright field of the first frame shows their shape.
            lens = self.frames[0].amplitude
        else:
            edge = g.aperture / (2 * g.wavelength * g.focal_length)
            lens = (abs(fx) < edge) & (abs(fy) < edge)
        probe = xp.fft.fftshift(xp.fft.ifft2(lens * xp.exp(-1j * np.pi * g.wavelength * g.defocus * (fx**2 + fy**2))))
        # fft2(wave) / size conserves energy, so the probe has to carry all the counts of a frame.
        scale = float((self.frames[0].amplitude ** 2).sum()) / float((abs(probe) ** 2).sum())
        return (probe * np.sqrt(scale)).astype(xp.complex64)

    def step(self):
        """Updates the object, and later the probe, with one frame."""
        if self.pending:
            frame = self.frames[self.pending.popleft()]
        else:
            if not self.queue:
                self.queue.extend(self.random.permutation(len(self.frames)))
            frame = self.frames[self.queue.popleft()]
        row, column = frame.corner
        window = self.object[row:row + self.size, column:column + self.size]
        before = window.copy()
        wave = self.probe * before
        detector = xp.fft.fft2(wave) / self.size
        measured = detector * (frame.amplitude / (abs(detector) + 1e-6))
        detector = xp.where(frame.valid, measured, detector)
        change = (xp.fft.ifft2(detector) * self.size - wave).astype(xp.complex64)
        window += 0.9 * xp.conj(self.probe) * change / (abs(self.probe) ** 2).max()
        if len(self.frames) >= PROBE_FROM and self.updates >= 2 * len(self.frames):
            self.probe += 0.5 * xp.conj(before) * change / (abs(before) ** 2).max()
            self.probe_updates += 1
        self.updates += 1

    def error(self, frames=None):
        """Normalized squared amplitude residual over the selected diffraction frames."""
        if frames is None:
            frames = self.frames
        # Sums stay on the GPU until the end. A mask index or a float() per frame waits for the GPU each
        # time, which took seconds for a scan, while the next scan's frames piled up.
        difference = total = xp.zeros((), xp.float64)
        for frame in frames:
            row, column = frame.corner
            wave = self.probe * self.object[row:row + self.size, column:column + self.size]
            model = abs(xp.fft.fft2(wave)) / self.size
            difference = difference + (xp.where(frame.valid, model - frame.amplitude, 0) ** 2).sum(dtype=xp.float64)
            total = total + (xp.where(frame.valid, frame.amplitude, 0) ** 2).sum(dtype=xp.float64)
        difference, total = float(difference), float(total)
        return difference / total if total else float("inf")

    def picture(self):
        """The phase of the middle of the object, in radians."""
        size = self.geometry.view
        corner = (self.extent - size) // 2
        middle = self.object[corner:corner + size, corner:corner + size]
        phase = xp.angle(middle * xp.conj(middle.mean()))
        return (phase if xp is np else xp.asnumpy(phase)).astype(np.float32)
