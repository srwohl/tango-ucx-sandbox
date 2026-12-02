"""Runs a pipeline from a recipe in recipes/. Ctrl-C stops everything."""

import argparse
import sys
import tomllib
from pathlib import Path

from device.launch import Launcher

BUDGET_MIB = 8  # of each device that does not set budget_mib. Large images need more.
HERE = Path(__file__).parent
# Keys of a recipe entry that the launcher reads. All others become Tango properties of the device.
LAUNCH = {"block", "device", "show", "publishes"}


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


def program(block, cpp):
    """The server program of a block: its .py file, or with `cpp` its C++ build where there is one."""
    built = HERE / "build" / Path(block).name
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
    args = parser.parse_args()
    name, entries = recipe(args.recipe, args.set)

    # An entry with `device` names a device that runs elsewhere, in the Tango database of TANGO_HOST.
    names = {section: entry.get("device", f"demo/{name}/{section}") for section, entry in entries.items()}
    with Launcher(attach=any("device" in entry for entry in entries.values())) as launch:
        for section, entry in entries.items():
            properties = {key: v for key, v in entry.items() if key not in LAUNCH}
            if "upstream" in properties:
                properties["upstream"] = names[properties["upstream"]]
            if "device" in entry:
                launch.box(section, device=entry["device"], upstream=properties.get("upstream"))
                continue
            properties.setdefault("budget_mib", args.budget)
            launch.device(program(entry["block"], args.cpp), names[section], show=entry.get("show", False),
                          publishes=entry.get("publishes", True), **properties)
        launch.view(args.port)
        launch.wait()


if __name__ == "__main__":
    main()
