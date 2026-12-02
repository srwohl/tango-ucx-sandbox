"""Runs the pipeline. Ctrl-C stops everything."""

import argparse
import sys
from pathlib import Path

from device.launch import Launcher

BUDGET_MIB = 8  # of each device. Large images need more.
HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", metavar="DEVICE",
                        help="use this camera, in the Tango database of TANGO_HOST, instead of the simulated one")
    parser.add_argument("--budget", type=int, default=BUDGET_MIB, metavar="MIB", help="memory budget of each device")
    parser.add_argument("--slow", type=float, default=0, metavar="SECONDS",
                        help="make the tracker take this much longer per frame")
    parser.add_argument("--cpp", action="store_true", help="run the C++ stages instead of the Python ones")
    parser.add_argument("--port", type=int, default=8765, help="port of the live view")
    args = parser.parse_args()
    stage = HERE / ("build/stage" if args.cpp else "blocks/transforms/stage.py")

    with Launcher(attach=args.camera is not None) as launch:
        camera = args.camera or "demo/camera/1"
        correct, bin = "demo/stage/correct", "demo/stage/bin"
        if args.camera:
            launch.box("camera", device=camera)
        else:
            launch.device(HERE / "blocks/sources/camera.py", camera, budget_mib=args.budget)
        launch.device(stage, correct, transform="correct", upstream=camera, budget_mib=args.budget)
        launch.device(stage, bin, transform="bin", upstream=correct, budget_mib=args.budget)
        track = launch.program("track", [sys.executable, HERE / "blocks/sinks/track.py", bin, "--delay", str(args.slow),
                                         "--budget", f"{max(2, args.budget // 4)}MiB"], show=True)
        launch.box("track", track, upstream=bin)
        launch.view(args.port)
        launch.wait()


if __name__ == "__main__":
    main()
