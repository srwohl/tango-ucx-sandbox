"""The recorded scans the demo can replay, and the geometry the solver needs for each.

The simulator, the PandA replay and the solver import this, as blocks.datasets.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Geometry:
    energy_kev: float
    distance: float  # sample to detector, metres
    pixel: float  # detector pixel, metres
    scan_radius: float  # of the positions around the middle of the scan, metres
    # The first probe. With an aperture and a focal length it is a square lens, defocused. Without them it is
    # the amplitude of the first frame, defocused.
    defocus: float
    aperture: float | None = None
    focal_length: float | None = None
    view: int = 560  # side of the picture shown, in object pixels

    @property
    def wavelength(self):
        return 12.39842e-10 / self.energy_kev


@dataclass(frozen=True)
class Dataset:
    folder: str  # in testdata
    title: str
    detector: tuple[str, int, int]  # description, width and height in pixels
    roi: tuple[int, int, int]  # top, left and side, in pixels
    geometry: Geometry
    period: float  # default seconds per frame
    frames: int  # per scan
    scans: tuple[int, ...] = field(default=())  # replayed one after another, or the only one if empty
    continuous: bool = False  # the same area again and again: each scan continues from the one before


NANOMAX = Dataset(
    folder="nanomax-ptycho-eiger2x4m", title="NanoMAX EH1, Siemens star",
    detector=("Dectris Eiger2 X 4M", 2068, 2162), roi=(1084, 429, 512),
    geometry=Geometry(energy_kev=17.0, distance=7.18, pixel=75e-6, scan_radius=3.2e-6, defocus=1.5e-3,
                      aperture=525e-6, focal_length=0.2),
    period=0.1, frames=169)

# The cubes are solid in the first scans and hollow in the last ones. Scans before 240 show little but the scan's own
# grid. 265 and 276 were never published. Scan 290 is not part of the series: it was taken elsewhere on the sample.
DAMAGED = {242, 244, 250, 253, 255, 256, 266, 269, 271, 273}  # in the published archive
CU2O = Dataset(
    folder="petra3-cu2o-insitu-ptycho", title="PETRA III P06, Cu2O nanocubes hollowing in solution",
    detector=("Dectris Eiger2 512", 512, 512), roi=(128, 128, 256),
    geometry=Geometry(energy_kev=15.25, distance=3.435, pixel=75e-6, scan_radius=6.4e-6, defocus=2e-3,
                      view=800),
    period=0.02, frames=1681, continuous=True,
    scans=tuple(n for n in range(240, 284) if n not in DAMAGED | {265, 276}))

DATASETS = {"nanomax": NANOMAX, "cu2o": CU2O}


def scan_path(root, number):
    """The file of one scan of the Cu2O series. `root` is the dataset's folder."""
    return f"{root}/raw/scan_{number:05d}.h5"
