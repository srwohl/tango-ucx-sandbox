"""Takes scans with an EIGER2 over its SIMPLON interface, as a beamline's control system would."""

import argparse
import json
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", required=True, help="address, as host:port")
    parser.add_argument("--frames", type=int, default=169)
    parser.add_argument("--period", type=float, default=0.1, help="seconds per frame")
    parser.add_argument("--scans", type=int, default=1, help="how many scans, one after another")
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
    for _ in range(args.scans):
        put("command/arm")
        print("scan started", flush=True)
        put("command/trigger")
        put("command/disarm")
        print("scan finished", flush=True)


if __name__ == "__main__":
    main()
