"""Reads the event trace that tango-ucx processes write to TANGO_UCX_TRACE_DIR."""

import mmap
import struct
from pathlib import Path

HEADER, RECORD = struct.Struct("<QIIQQQ24s"), struct.Struct("<QQQQQII")
MAGIC, VERSION = 0x3143525458435554, 1
EVENTS = {1: "InstanceBegin", 2: "Phase", 10: "Grant", 11: "Acquire", 12: "Publish", 13: "Cancel", 14: "Route",
          15: "RouteCancelled", 16: "Pressure", 17: "Ungrant", 20: "Open", 22: "Send", 23: "SendDone", 24: "Skip",
          25: "CreditIn", 26: "Retire", 27: "EndOut", 30: "SubOpen", 31: "Arrive", 32: "Landed", 33: "Batch",
          34: "Read", 35: "Release", 36: "CreditOut", 37: "EndIn"}
SETUP = {"InstanceBegin", "Phase", "Open", "Retire", "EndOut", "SubOpen", "EndIn"}


class Trace:
    def __init__(self, directory):
        self.directory, self.files = Path(directory), {}

    def poll(self):
        """The events of all processes since the last call, in time order.

        Keys are text, because JavaScript cannot hold 64-bit integers.
        """
        for path in self.directory.glob("*.trace"):
            if path not in self.files and path.stat().st_size > HEADER.size:
                with open(path, "rb") as f:
                    memory = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                magic, version, size, *_ = HEADER.unpack_from(memory)
                if magic == 0:
                    continue  # not written yet
                if (magic, version, size) != (MAGIC, VERSION, RECORD.size):
                    raise ValueError(f"{path} is not a version {VERSION} tango-ucx trace")
                self.files[path] = [memory, 0]
        events = []
        for state in self.files.values():
            memory, position = state
            _, _, _, capacity, pid, head, _ = HEADER.unpack_from(memory)
            for at in range(max(position, head - capacity), head):
                record = RECORD.unpack_from(memory, HEADER.size + at % capacity * RECORD.size)
                stamp, ns, key, a, b, event, c = record
                if stamp == at + 1 and event in EVENTS:
                    events.append((ns, {"e": EVENTS[event], "p": pid, "k": str(key), "a": str(a), "b": b, "c": c}))
            state[1] = head
        events.sort(key=lambda event: event[0])
        return [event for _, event in events]
