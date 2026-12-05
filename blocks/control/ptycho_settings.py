"""Tango controls for the synthetic ptychography source in the EIGER simulator.

Each write updates pending settings on the simulator. The effective settings and compression readbacks
change together only after its next successful arm.
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from tango import AttrWriteType, DevState
from tango.server import Device, attribute, device_property, run


class PtychoSettings(Device):
    detector = device_property(dtype=str, default_value="http://127.0.0.1:18080",
                               doc="base URL of the EIGER simulator's HTTP interface")

    def init_device(self):
        super().init_device()
        self.set_state(DevState.ON)

    def request(self, method, path, body=None):
        payload = None if body is None else json.dumps({"value": body}).encode()
        request = urllib.request.Request(self.detector.rstrip("/") + path, payload,
                                         {"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.loads(response.read())
        except (OSError, urllib.error.HTTPError, json.JSONDecodeError) as error:
            detail = error.read().decode(errors="replace") if isinstance(error, urllib.error.HTTPError) else str(error)
            raise RuntimeError(f"ptycho simulator request {method} {path} failed: {detail}") from error
        return result

    def simulator_state(self):
        return self.request("GET", "/ptycho/api/1.0.0/state")

    def read_setting(self, name):
        return self.simulator_state()["pending"][name]

    def write_setting(self, name, value):
        self.request("PUT", "/ptycho/api/1.0.0/settings", {name: value})

    def read_photons(self):
        return float(self.read_setting("photons"))

    def write_photons(self, value):
        self.write_setting("photons", float(value))

    photons = attribute(dtype=float, access=AttrWriteType.READ_WRITE, fget=read_photons, fset=write_photons,
                        min_value=0, doc="mean photons per frame")

    def read_positions(self):
        return int(self.read_setting("positions"))

    def write_positions(self, value):
        self.write_setting("positions", int(value))

    positions = attribute(dtype=int, access=AttrWriteType.READ_WRITE, fget=read_positions, fset=write_positions,
                          min_value=1, doc="number of scan positions (frames)")

    def read_step(self):
        return float(self.read_setting("step"))

    def write_step(self, value):
        self.write_setting("step", float(value))

    step = attribute(dtype=float, access=AttrWriteType.READ_WRITE, fget=read_step, fset=write_step,
                     doc="scan step in micrometres")

    def read_defocus(self):
        return float(self.read_setting("defocus"))

    def write_defocus(self, value):
        self.write_setting("defocus", float(value))

    defocus = attribute(dtype=float, access=AttrWriteType.READ_WRITE, fget=read_defocus, fset=write_defocus,
                        doc="probe defocus in metres")

    def read_object(self):
        return str(self.read_setting("object"))

    def write_object(self, value):
        self.write_setting("object", str(value))

    object = attribute(dtype=str, access=AttrWriteType.READ_WRITE, fget=read_object, fset=write_object,
                       doc="siemens or an image path")

    def read_seed(self):
        return int(self.read_setting("seed"))

    def write_seed(self, value):
        self.write_setting("seed", int(value))

    seed = attribute(dtype=int, access=AttrWriteType.READ_WRITE, fget=read_seed, fset=write_seed, min_value=0)

    def read_size(self):
        return str(self.read_setting("size"))

    def write_size(self, value):
        self.write_setting("size", str(value))

    size = attribute(dtype=str, access=AttrWriteType.READ_WRITE, fget=read_size, fset=write_size,
                     doc="detector width x height, such as 4148x4362")

    def read_bits(self):
        return int(self.read_setting("bits"))

    def write_bits(self, value):
        self.write_setting("bits", int(value))

    bits = attribute(dtype=int, access=AttrWriteType.READ_WRITE, fget=read_bits, fset=write_bits)

    def read_median_bytes(self):
        return float(self.simulator_state()["stats"].get("median_bytes", 0))

    median_bytes = attribute(dtype=float, fget=read_median_bytes, doc="median compressed bytes per frame")

    def read_max_bytes(self):
        return float(self.simulator_state()["stats"].get("max_bytes", 0))

    max_bytes = attribute(dtype=float, fget=read_max_bytes, doc="largest compressed frame in bytes")

    def read_ratio(self):
        return float(self.simulator_state()["stats"].get("ratio", 0))

    ratio = attribute(dtype=float, fget=read_ratio, doc="raw frame bytes divided by median compressed bytes")

    def read_band_share(self):
        return float(self.simulator_state()["stats"].get("band_share", 0))

    band_share = attribute(dtype=float, fget=read_band_share,
                           doc="median share of compressed bytes in the ROI row band")

    def read_effective(self):
        return json.dumps(self.simulator_state().get("effective"))

    effective = attribute(dtype=str, fget=read_effective, doc="settings used for the last successful arm")

    def read_error(self):
        return str(self.simulator_state().get("error") or "")

    error = attribute(dtype=str, fget=read_error, doc="last ptychography generation or replay error")


if __name__ == "__main__":
    run((PtychoSettings,), args=[Path(sys.argv[0]).stem, *sys.argv[1:]])
