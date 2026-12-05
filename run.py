"""Runs a pipeline from a recipe in recipes/. Ctrl-C stops everything."""

import argparse
import os
import re
import sys
import tomllib
from pathlib import Path

from device.launch import Launcher, free_port

BUDGET_MIB = 8  # of each device that does not set budget_mib. Large images need more.
HERE = Path(__file__).parent
# Keys of a recipe entry that the launcher reads. All others become Tango properties of a device, or
# --key value options of a program.
LAUNCH = {"block", "program", "device", "show", "publishes", "once", "instances", "button", "stop_group"}


def value(text):
    """A --set value as TOML reads it (number, boolean, quoted string), or else as plain text."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def recipe(name, settings):
    path = Path(name) if name.endswith(".toml") else HERE / "recipes" / f"{name}.toml"
    if not path.exists():
        sys.exit(f"no recipe {path}. The recipes are {', '.join(p.stem for p in (HERE / 'recipes').glob('*.toml'))}")
    entries = tomllib.loads(path.read_text())
    for setting in settings:
        key, _, text = setting.partition("=")
        section, _, field = key.partition(".")
        if section not in entries or not field or not text:
            sys.exit(f"--set {setting}: expected SECTION.KEY=VALUE with a section of {path.name}")
        entries[section][field] = value(text)
    return path.stem, entries


def fill(entries, logs, names):
    """Replaces in every text {port.NAME} with a free port, the same for the same NAME, {device.SECTION} with
    the Tango name of that section's device, {logs} and {root}."""
    ports = {}

    def one(match):
        if match[1] == "logs":
            return str(logs)
        if match[1] == "root":
            return str(HERE)
        if match[1].startswith("device."):
            return ",".join(names[match[3]])
        return str(ports.setdefault(match[2], free_port()))

    for entry in entries.values():
        for key, v in entry.items():
            if isinstance(v, str):
                entry[key] = re.sub(r"\{(logs|root|port\.(\w+)|device\.(\w+))\}", one, v)


def devices(recipe, section, entry):
    """The Tango names of a section's devices: one, `instances` of them, or the `device` that runs elsewhere."""
    if "device" in entry:
        return [entry["device"]]
    count, base = entry.get("instances", 1), f"demo/{recipe}/{section}"
    return [base] if count == 1 else [f"{base}-{i}" for i in range(count)]


def subscribers(entries, names, section):
    """How many every and pull subscriptions the devices of `section` wait for before a series starts."""
    return sum(len(names[other]) for other, entry in entries.items()
               if entry.get("upstream") == section and entry.get("delivery", "every") != "latest")


def program(block, cpp):
    """The server program of a block: its .py file, or with `cpp` its C++ build where there is one."""
    built = HERE / "build" / os.environ.get("PIXI_ENVIRONMENT_NAME", "default") / Path(block).name
    return built if cpp and built.exists() else HERE / "blocks" / f"{block}.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", nargs="?", default="beam", help="a name in recipes/, or a .toml file")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="change a setting of the recipe, for example track.delay=0.06")
    parser.add_argument("--budget", type=int, default=BUDGET_MIB, metavar="MIB",
                        help="memory budget of each device that does not set budget_mib")
    parser.add_argument("--cpp", action="store_true", help="run the C++ build of a block where there is one")
    parser.add_argument("--port", type=int, default=8765, help="port of the live view")
    parser.add_argument("--share", type=int, metavar="PORT",
                        help="run this run's Tango database at this host's name and PORT, not 127.0.0.1, so "
                             "that recipes on other hosts can use it: TANGO_HOST=<this host>:PORT there")
    args = parser.parse_args()
    name, entries = recipe(args.recipe, args.set)

    # An entry with `device` names a device that runs elsewhere, in the Tango database of TANGO_HOST.
    names = {section: devices(name, section, entry) for section, entry in entries.items()}
    with Launcher(attach=any("device" in entry for entry in entries.values()), share=args.share) as launch:
        fill(entries, launch.logs, names)
        for section, entry in entries.items():
            properties = {key: v for key, v in entry.items() if key not in LAUNCH}
            if "program" in entry:
                # A program that is not a device, such as a detector simulator. Its settings are options.
                command = [sys.executable, str(HERE / "blocks" / f"{entry['program']}.py")]
                options = [text for key, v in properties.items() for text in (f"--{key.replace('_', '-')}", str(v))]
                pid = launch.program(section, [*command, *options], show=entry.get("show", False),
                                     once=entry.get("once", False), stop_group=entry.get("stop_group", False))
                if entry.get("show", False) or not entry.get("once", False) or entry.get("button", False):
                    # With `button`, the live view can run it again, with other numbers.
                    launch.box(section, pid, command=command if entry.get("button") else None, options=properties)
                continue
            if "upstream" in properties:
                # Several devices, such as pullers, are named together, separated by commas.
                properties["upstream"] = ",".join(names[properties["upstream"]])
            if "device" in entry:
                launch.box(section, device=entry["device"], upstream=properties.get("upstream"))
                continue
            properties.setdefault("budget_mib", args.budget)
            properties.setdefault("start_every", subscribers(entries, names, section))
            group = None if len(names[section]) == 1 else {
                "name": section, "count": len(names[section]),
                "delivery": entry.get("delivery", "every"), "range": entry.get("range", 1)}
            for device in names[section]:
                launch.device(program(entry["block"], args.cpp), device, show=entry.get("show", False),
                              publishes=entry.get("publishes", True), group=group, **properties)
        launch.view(args.port)
        launch.wait()


if __name__ == "__main__":
    main()
