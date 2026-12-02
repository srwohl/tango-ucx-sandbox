"""Ptychography by ePIE (Maiden and Rodenburg, 2009). Runs on the GPU if CuPy finds one."""

import os
import sys

import numpy as np

# CuPy looks for the CUDA headers here. An activated environment sets it.
os.environ.setdefault("CUDA_PATH", f"{sys.prefix}/targets/x86_64-linux")
try:
    import cupy as xp

    xp.cuda.runtime.getDeviceCount()
except Exception:  # no CuPy, or no GPU
    xp = np

# The scan of NanoMAX EH1 at 17 keV, https://zenodo.org/records/18241822
WAVELENGTH = 12.39842e-10 / 17.0
DISTANCE = 7.18
PIXEL = 75e-6
APERTURE, FOCAL_LENGTH, DEFOCUS = 525e-6, 0.2, 1.5e-3
SCAN_RADIUS = 3.2e-6

PROBE_FROM = 60  # frames. Refining the probe earlier makes it diverge.


class Solver:
    def __init__(self, size, probe=None):
        """`probe` is a probe refined earlier. Without it, the solver starts from the optics."""
        self.size = size
        self.pixel = WAVELENGTH * DISTANCE / (size * PIXEL)  # of the object, in metres
        self.extent = size + 2 * int(SCAN_RADIUS / self.pixel) + 4
        self.probe = probe
        self.frames, self.corners = [], []
        self.queue, self.updates = [], 0
        self.random = np.random.default_rng(1)
        self.restart()

    def restart(self):
        """Forgets the object but keeps the probe. Clears the defects of an early, partial scan."""
        self.object = xp.ones((self.extent, self.extent), xp.complex64)

    def add(self, image, x, y):
        """`image` may be in host or GPU memory. The solver keeps its own copy, where it works."""
        # The detector is mounted upside down, and the sample moves against the beam in y.
        image = xp.asarray(image)[::-1]
        valid = image < 2**31
        amplitude = xp.sqrt(xp.where(valid, image, 0)).astype(xp.float32)
        self.valid = xp.fft.ifftshift(valid)
        self.frames.append(xp.fft.ifftshift(amplitude))
        self.corners.append((round((SCAN_RADIUS - y * 1e-6) / self.pixel), round((SCAN_RADIUS + x * 1e-6) / self.pixel)))
        self.queue.insert(0, len(self.frames) - 1)
        if self.probe is None:
            self.probe = self._first_probe()

    def _first_probe(self):
        f = xp.fft.fftfreq(self.size, self.pixel)
        fy, fx = xp.meshgrid(f, f, indexing="ij")
        edge = APERTURE / (2 * WAVELENGTH * FOCAL_LENGTH)
        lens = (abs(fx) < edge) & (abs(fy) < edge)
        probe = xp.fft.fftshift(xp.fft.ifft2(lens * xp.exp(-1j * np.pi * WAVELENGTH * DEFOCUS * (fx**2 + fy**2))))
        scale = float((self.frames[0] ** 2).sum()) / self.size**2 / float((abs(probe) ** 2).sum())
        return (probe * np.sqrt(scale)).astype(xp.complex64)

    def step(self):
        """Updates the object, and later the probe, with one frame."""
        if not self.queue:
            self.queue = list(self.random.permutation(len(self.frames)))
        k = self.queue.pop(0)
        row, column = self.corners[k]
        window = self.object[row:row + self.size, column:column + self.size]
        before = window.copy()
        wave = self.probe * before
        detector = xp.fft.fft2(wave) / self.size
        measured = detector * (self.frames[k] / (abs(detector) + 1e-6))
        detector = xp.where(self.valid, measured, detector)
        change = (xp.fft.ifft2(detector) * self.size - wave).astype(xp.complex64)
        window += 0.9 * xp.conj(self.probe) * change / (abs(self.probe) ** 2).max()
        if len(self.frames) >= PROBE_FROM and self.updates >= 2 * len(self.frames):
            self.probe += 0.5 * xp.conj(before) * change / (abs(before) ** 2).max()
        self.updates += 1

    def error(self):
        difference = total = 0.0
        for frame, (row, column) in zip(self.frames, self.corners):
            wave = self.probe * self.object[row:row + self.size, column:column + self.size]
            model = abs(xp.fft.fft2(wave)) / self.size
            difference += float(((model - frame)[self.valid] ** 2).sum())
            total += float((frame[self.valid] ** 2).sum())
        return difference / total

    def picture(self, size=560):
        """The phase of the middle of the object, in radians."""
        corner = (self.extent - size) // 2
        middle = self.object[corner:corner + size, corner:corner + size]
        phase = xp.angle(middle * xp.conj(middle.mean()))
        return (phase if xp is np else xp.asnumpy(phase)).astype(np.float32)
