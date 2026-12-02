"""Runs live ptychography on a replayed EIGER scan. Ctrl-C stops everything."""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE.parent))
from device.launch import Launcher, free_port

REPOSITORIES = Path.home() / "repo"
ROI = "1084,429,512"  # y, x and size, around the direct beam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPOSITORIES / "ucx-tango/testdata/nanomax-ptycho-eiger2x4m",
                        help="directory of the NanoMAX scan")
    parser.add_argument("--simulator", type=Path, default=REPOSITORIES / "basler-ucx/eiger-simulator",
                        help="directory of the EIGER simulator, with its .venv")
    parser.add_argument("--period", type=float, default=0.1, help="seconds per frame of the scan")
    parser.add_argument("--port", type=int, default=8765, help="port of the live view")
    args = parser.parse_args()

    with Launcher() as launch:
        http, stream = free_port(), free_port()
        launch.program("simulator", [args.simulator / ".venv/bin/python", HERE / "simulator.py", args.data, launch.logs,
                                     "--host", "127.0.0.1", "--port", str(http),
                                     "--zmq", f"tcp://127.0.0.1:{free_port()}", "--zmq-v2", f"tcp://127.0.0.1:{stream}"])
        eiger, solver = "ptycho/detector/eiger", "ptycho/solver/1"
        # A 512 x 512 frame of 32 bits is 1 MiB.
        launch.device(HERE / "eiger.py", eiger, show=True, stream=f"tcp://127.0.0.1:{stream}", roi=ROI,
                      positions=launch.logs / "positions.csv", budget_mib=32)
        launch.device(HERE / "solver.py", solver, show=True, upstream=eiger, start_every=0, budget_mib=64)
        launch.program("scan", [sys.executable, HERE / "scan.py", f"127.0.0.1:{http}", "--period", str(args.period)],
                       once=True)
        print(f"another scan: python ptycho/scan.py 127.0.0.1:{http}", flush=True)
        launch.view(args.port)
        launch.wait()


if __name__ == "__main__":
    main()
