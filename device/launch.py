"""Starts Tango device servers and other programs together, and stops them together."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def interrupted(*_):
    # Under "pixi run", Ctrl-C arrives twice. The second must not cut the cleanup short.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def port_free(port):
    """Whether nothing listens on `port` of this host."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # a run that just ended leaves TIME_WAIT
        try:
            s.bind(("", port))
            return True
        except OSError:
            return False


class Launcher:
    """A context in which programs run. By default it has its own Tango database.

    With `attach`, it uses the database in TANGO_HOST and removes its devices from it at the end. With
    `share`, a port, its own database is at this host's name and that port, for other hosts to attach to.
    """

    def __init__(self, attach=False, share=None):
        self.attach = attach
        self.share = share
        # In the system's temporary folder, unless SANDBOX_LOGS names another, as the tests do.
        self.logs = Path(tempfile.mkdtemp(prefix="tango-ucx-pipeline-", dir=os.environ.get("SANDBOX_LOGS")))
        self.running = []
        self.registered = []
        self.once = set()
        self.boxes = []  # of the live view
        self.trace = tempfile.mkdtemp(prefix="tango-ucx-trace-", dir="/dev/shm")
        os.environ["TANGO_UCX_TRACE_DIR"] = self.trace

    def __enter__(self):
        signal.signal(signal.SIGINT, interrupted)
        signal.signal(signal.SIGTERM, interrupted)
        try:
            self._connect()
        except BaseException:
            self._stop()
            raise
        print(f"TANGO_HOST={os.environ['TANGO_HOST']}  logs in {self.logs}", flush=True)
        return self

    def __exit__(self, kind, *_):
        self._stop()
        return kind is KeyboardInterrupt

    def _connect(self):
        import_error = "set TANGO_HOST to the Tango database of the camera"
        if self.attach and "TANGO_HOST" not in os.environ:
            sys.exit(import_error)
        if not self.attach:
            port = self.share or free_port()
            if self.share and not port_free(port):
                # Another database, likely of an earlier run: its devices would be taken for ours.
                sys.exit(f"port {port} is in use on this host; is an earlier run still going?")
            os.environ["TANGO_HOST"] = f"{socket.getfqdn() if self.share else '127.0.0.1'}:{port}"
            os.environ["PYTANGO_DATABASE_NAME"] = str(self.logs / "tango.db")
            # Shared, it listens on every address of the host, not only the one its name has.
            listen = ["--host", "0.0.0.0"] if self.share else []
            self.program("database", [sys.executable, Path(__file__).parent / "tango_database.py", *listen,
                                      "--port", str(port), "2"])
        import tango

        for _ in range(100):
            try:
                self.db = tango.Database()
                return
            except tango.DevFailed:
                time.sleep(0.2)
        sys.exit(f"no Tango database answers at {os.environ['TANGO_HOST']}")

    def program(self, name, command, show=False, once=False, stop_group=False):
        """Starts a program. `show` prints its output here. Unless `once`, it must keep running.

        For programs that start subprocesses, `stop_group` sends shutdown signals to the entire group.
        """
        output = None if show else open(self.logs / f"{name}.log", "w")
        # Its own process group, so Ctrl-C reaches only the launcher and the stop order holds.
        process = subprocess.Popen(command, stdout=output, stderr=output, process_group=0)
        self.running.append((name, process, stop_group))
        if once:
            self.once.add(name)
        return process.pid

    def device(self, program, name, show=False, publishes=True, group=None, **properties):
        """Registers a device of a server program (a .py file or an executable) and starts it.

        A device that only subscribes (`publishes` false) has no image in the live view. The devices of
        one `group`, such as pullers, share a column of the live view.
        """
        import tango

        program = Path(program)
        server = f"{program.stem}/{name.replace('/', '-')}"
        if self.db.get_device_exported(name).value_string:
            sys.exit(f"the device {name} is already running in this Tango database")
        info = tango.DbDevInfo()
        info.server, info._class, info.name = server, "".join(part.capitalize() for part in program.stem.split("_")), name
        self.db.add_device(info)
        self.registered.append((server, name))
        self.db.put_device_property(name, {key: [str(value)] for key, value in properties.items()})
        command = [sys.executable, program] if program.suffix == ".py" else [program]
        pid = self.program(server.replace("/", "-"), [*command, server.split("/")[1]], show)
        self.box(name.split("/")[-1] if name.split("/")[-1] != "1" else program.stem, pid,
                 name if publishes else None, properties.get("upstream"), controls=name, group=group)

    def box(self, title, pid=None, device=None, upstream=None, controls=None, command=None, options=None,
            group=None):
        """Gives a program, or a device that runs elsewhere, a box in the live view.

        `device` has its images shown; `controls`, a device of ours, has its settings shown. A program
        with a `command` can be run again from the view, with its `options` as --name value, of which
        the numbers can be changed there. Boxes of one `group` ({"name", "count", "delivery", "range"}),
        the instances of a recipe section, are drawn one above the other.
        """
        self.boxes.append({"title": title, "pid": pid, "device": device, "upstream": upstream,
                           "controls": controls or device, "command": command, "options": options or {},
                           "group": group})

    def view(self, port):
        """Starts the live view of all boxes so far."""
        boxes = self.logs / "boxes.json"
        boxes.write_text(json.dumps(self.boxes))
        view = Path(__file__).parent.parent / "view" / "view.py"
        self.program("view", [sys.executable, view, str(port), boxes])
        print(f"open http://127.0.0.1:{port}", flush=True)

    def wait(self):
        """Returns when a program stops, or on Ctrl-C."""
        while True:
            for name, process, _ in self.running:
                code = process.poll()
                if code is not None and not (name in self.once and code == 0):
                    log = self.logs / f"{name}.log"
                    sys.exit(f"{log.read_text() if log.exists() else ''}{name} stopped with "
                             f"{signal.Signals(-code).name if code < 0 else f'exit code {code}'}. Logs are in {self.logs}")
            time.sleep(0.5)

    def _stop(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for _, process, stop_group in reversed(self.running):
            if stop_group:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                process.terminate()
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if stop_group:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        shutil.rmtree(self.trace, ignore_errors=True)
        if self.attach:
            for server, name in self.registered:
                self.db.delete_device(name)
                self.db.delete_server(server)
