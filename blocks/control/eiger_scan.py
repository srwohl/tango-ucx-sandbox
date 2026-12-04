"""Takes scans with an EIGER2 over its SIMPLON interface, as a beamline's control system would.

With --panda it arms that PandA too, with the series the detector gives at its arm, before it triggers the
detector: the PandA then captures one sample position per exposure, at the same period.
"""

import argparse
import json
import sys
import time
import urllib.request


def wait_for(name):
    """Waits until the Tango device `name` answers. A detector does not wait for its receiver."""
    import tango

    for _ in range(300):
        try:
            tango.DeviceProxy(name).ping()
            break
        except tango.DevFailed:
            time.sleep(0.2)
    else:
        sys.exit(f"{name} does not answer")
    time.sleep(1)  # its pullers connect as its first series begins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", required=True, help="address, as host:port")
    parser.add_argument("--frames", type=int, default=169)
    parser.add_argument("--period", type=float, default=0.1, help="seconds per frame")
    parser.add_argument("--scans", type=int, default=1, help="how many scans, one after another")
    parser.add_argument("--wait-for", metavar="DEVICE",
                        help="a Tango device that must be running first, such as the detector's front device")
    parser.add_argument("--panda", metavar="DEVICE", help="a PandA to arm with each scan, as sources/panda_replay")
    args = parser.parse_args()

    def put(path, value=None, module="detector"):
        body = None if value is None else json.dumps({"value": value}).encode()
        request = urllib.request.Request(f"http://{args.detector}/{module}/api/1.8.0/{path}", body,
                                         {"Content-Type": "application/json"}, method="PUT")
        return urllib.request.urlopen(request, timeout=600).read()

    for _ in range(150):
        try:
            status = f"http://{args.detector}/detector/api/1.8.0/status/state"
            state = json.load(urllib.request.urlopen(status, timeout=2))["value"]
            break
        except OSError:
            time.sleep(0.2)
    else:
        sys.exit(f"no detector answers at {args.detector}")
    if state == "na":
        put("config/mode", "enabled", "stream")
        put("config/format", "cbor", "stream")
        put("config/compression", "bslz4")
        put("command/initialize")
    put("config/nimages", args.frames)
    put("config/frame_time", args.period)
    put("config/count_time", args.period * 0.9)
    if args.wait_for:
        wait_for(args.wait_for)
    panda = None
    if args.panda:
        import tango

        wait_for(args.panda)
        panda = tango.DeviceProxy(args.panda)
    for _ in range(args.scans):
        series = json.loads(put("command/arm"))["sequence id"]
        if panda:
            panda.Arm([series, args.frames, args.period])
        print(f"scan started, series {series}", flush=True)
        put("command/trigger")
        put("command/disarm")
        print("scan finished", flush=True)


if __name__ == "__main__":
    main()
