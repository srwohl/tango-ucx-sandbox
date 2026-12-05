#!/usr/bin/env bash
# Check the synthetic ptychography source on a compute node.
#
#   tools/ptycho_sim_check.sh
#   tools/ptycho_sim_check.sh --photons 1e7,1e8,1e9 --positions 4 --scan
#   tools/ptycho_sim_check.sh --size 512x512 --positions 2 --scan-frames 2 --share 18765
#
# The size defaults to the full 4148x4362 EIGER2 X 16M. Few positions keep the smoke check practical.
# `--scan` also runs a short arm/trigger/disarm through blocks/control/eiger_scan.py and the recipe front.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$here"
if [[ -z ${DEPLOY_ROOT:-} && -f ../deploy.env ]]; then
    # On a deployed host: pixi, HOME and the caches, which a plain `ssh host command` does not set up.
    # shellcheck source=/dev/null
    source ../deploy.env
fi

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//' >&2
    exit 2
}

size=4148x4362
photons=1e7,1e8,1e9
positions=4
scan=no
scan_frames=4
period=0.01
share=
while (($#)); do
    case $1 in
        --size) (($# >= 2)) || usage; size=$2; shift ;;
        --photons) (($# >= 2)) || usage; photons=$2; shift ;;
        --positions) (($# >= 2)) || usage; positions=$2; shift ;;
        --scan) scan=yes ;;
        --scan-frames) (($# >= 2)) || usage; scan_frames=$2; shift ;;
        --period) (($# >= 2)) || usage; period=$2; shift ;;
        --share) (($# >= 2)) || usage; share=$2; shift ;;
        -h|--help) usage ;;
        *) usage ;;
    esac
    shift
done

command -v pixi >/dev/null || { echo "ptycho-sim-check: pixi is required" >&2; exit 1; }
# Quiet: pixi repeats its manifest warnings on every run. Errors still show.
pixi() { command pixi --quiet "$@"; }
echo "ptycho-sim-check: the first run installs the sim environment, which takes some minutes"
command -v setsid >/dev/null || { echo "ptycho-sim-check: setsid is required for cleanup" >&2; exit 1; }
[[ $positions =~ ^[1-9][0-9]*$ && $scan_frames =~ ^[1-9][0-9]*$ ]] || {
    echo "ptycho-sim-check: positions and scan-frames must be positive integers" >&2; exit 2;
}
[[ $size =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] || {
    echo "ptycho-sim-check: size must be WIDTHxHEIGHT" >&2; exit 2;
}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/ptycho-sim-check.XXXXXX")
groups=()
stop() {
    local group
    for group in "${groups[@]}"; do kill -TERM -- "-$group" 2>/dev/null || true; done
    for group in "${groups[@]}"; do
        for _ in {1..5}; do
            kill -0 "$group" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$group" 2>/dev/null || true
        wait "$group" 2>/dev/null || true
    done
}
cleanup() {
    stop
    rm -rf -- "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Parse the generator's final JSON line and its HDF5 band statistics. Bytes are converted to decimal MB,
# and MB/frame times 2000 Hz is decimal GB/s for the compressed stream at that acquisition rate.
pixi run -e sim python -c '
from blocks.ptycho_sim import array_backend
xp = array_backend()
print("backend: numpy" if xp.__name__ == "numpy" else
      "backend: cupy, " + xp.cuda.runtime.getDeviceProperties(0)["name"].decode())
'
# The ROI: the middle 512 x 512 (1925,1818,512 on the 16M), smaller on smaller frames.
width=${size%x*} height=${size#*x}
side=$((width < height ? width : height)); side=$((side < 512 ? side : 512))
roi="$(((height - side) / 2)),$(((width - side) / 2)),$side"
echo "ROI $roi (top,left,side)"
echo "photons/frame | MB/frame | ratio | ROI band share | GB/s @ 2000 Hz | s/frame"
IFS=, read -r -a sweep <<< "$photons"
((${#sweep[@]})) || { echo "ptycho-sim-check: --photons needs a comma-separated list" >&2; exit 2; }
for value in "${sweep[@]}"; do
    [[ -n $value ]] || { echo "ptycho-sim-check: empty photon value in --photons" >&2; exit 2; }
    out="$tmp/sweep-${value//[^[:alnum:]]/_}.h5"
    log="$tmp/generator.log"
    pixi run -e sim python -m blocks.ptycho_sim --out "$out" --size "$size" \
        --bits 16 --photons "$value" --positions "$positions" >"$log" 2>&1 || {
        tail -n 40 "$log" >&2
        exit 1
    }
    generator_json=$(tail -n 1 "$log")
    stats=$(pixi run -e sim python -m blocks.sources.ptycho_stats "$out" --roi "$roi") || {
        tail -n 40 "$log" >&2
        exit 1
    }
    pixi run -e sim python -c '
import json, sys
photons, generator, stats = sys.argv[1:]
g, s = json.loads(generator), json.loads(stats)
generator_frames, stats_frames = g["frames"], s["frames"]
if generator_frames != stats_frames:
    raise SystemExit(f"generator reported {generator_frames} frames, statistics read {stats_frames}")
mb = s["median_bytes"] / 1e6
ratio, share = s["ratio"], s["band_share"]
seconds = g["seconds"] / generator_frames  # generation and compression per frame, after the setup
print(f"{photons:>14} | {mb:8.3f} | {ratio:5.2f} | {share:14.5f} | {mb * 2:14.3f} | {seconds:7.3f}")
' "$value" "$generator_json" "$stats"
done

# Start one isolated recipe. Without --share, Launcher announces its dynamically selected TANGO_HOST;
# `--share PORT` asks Launcher to use that explicit Tango database port instead.
recipe_log="$tmp/recipe.log"
mkdir -p "$tmp/sandbox-logs"
export SANDBOX_LOGS="$tmp/sandbox-logs"
recipe_args=(pixi --quiet run -e cuda demo ptycho-sim "--set" "detector.size=\"$size\"" --port 0)
if [[ -n $share ]]; then recipe_args+=(--share "$share"); fi
setsid "${recipe_args[@]}" >"$recipe_log" 2>&1 &
recipe_group=$!
groups+=("$recipe_group")

end=$((SECONDS + 300))
while ((SECONDS < end)); do
    if ! kill -0 "$recipe_group" 2>/dev/null; then
        echo "ptycho-sim-check: the ptycho-sim recipe exited before it became ready:" >&2
        tail -n 50 "$recipe_log" >&2
        exit 1
    fi
    tango_host=$(sed -n 's/^TANGO_HOST=\([^ ]*\).*/\1/p' "$recipe_log" | head -n 1)
    [[ -n ${tango_host:-} ]] && break
    sleep 1
done
if [[ -z ${tango_host:-} ]] || ((SECONDS >= end)); then
    echo "ptycho-sim-check: Tango or simulator REST did not become ready in 300 s" >&2
    tail -n 50 "$recipe_log" >&2
    exit 1
fi
export TANGO_HOST=$tango_host
echo "ptycho-sim-check: recipe announced TANGO_HOST=$TANGO_HOST; waiting for its devices"

# First arm establishes a baseline. Then change photons through Tango and arm through the detector REST
# API; generation is intentionally tied to arm, so this also verifies the pending/effective boundary.
control_status=0
pixi run -e cuda python - "$positions" "$recipe_log" <<'PY' >"$tmp/control.log" 2>&1 || control_status=$?
import json, os, socket, sys, time, urllib.parse, urllib.request
import tango

positions, recipe_log = int(sys.argv[1]), sys.argv[2]
name = "demo/ptycho-sim/settings"
end = time.monotonic() + 300
detector_url = None
while time.monotonic() < end:
    try:
        host, port = os.environ["TANGO_HOST"].rsplit(":", 1)
        with socket.create_connection((host, int(port)), timeout=1):
            pass
        database = tango.Database()
        if database.get_device_exported(name).value_string:
            properties = database.get_device_property(name, ["detector"])
            detector_url = properties["detector"][0].rstrip("/")
            endpoint = urllib.parse.urlparse(detector_url)
            with socket.create_connection((endpoint.hostname, endpoint.port), timeout=1):
                pass
            with urllib.request.urlopen(detector_url + "/detector/api/1.8.0/status/state", timeout=2):
                break
    except (OSError, tango.DevFailed, KeyError, ValueError):
        pass
    time.sleep(1)
else:
    raise TimeoutError(f"Tango device {name} or simulator REST endpoint did not become ready")

print(f"PTYCHO_HTTP={urllib.parse.urlparse(detector_url).netloc}", flush=True)
print(f"ptycho-sim-check: Tango and detector REST are ready at {detector_url}", flush=True)
device = tango.DeviceProxy(name)
device.positions = positions
base = detector_url

def put(path, value=None, module="detector"):
    body = None if value is None else json.dumps({"value": value}).encode()
    request = urllib.request.Request(f"{base}/{module}/api/1.8.0/{path}", body,
        {"Content-Type": "application/json"}, method="PUT")
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()

def arm():
    put("command/arm")
    put("command/trigger")
    put("command/disarm")

# Match eiger_scan.py's one-time EIGER setup before the first arm.
for _ in range(150):
    try:
        with urllib.request.urlopen(base + "/detector/api/1.8.0/status/state", timeout=2) as response:
            state = json.load(response)["value"]
        break
    except OSError:
        time.sleep(0.2)
else:
    raise TimeoutError(f"EIGER REST status did not answer at {base}")
if state == "na":
    put("config/mode", "enabled", "stream")
    put("config/format", "cbor", "stream")
    put("config/compression", "bslz4")
    put("command/initialize")
put("config/nimages", positions)
put("config/frame_time", 0.01)
put("config/count_time", 0.009)

def wait_effective(expected):
    end = time.monotonic() + 600
    while time.monotonic() < end:
        error = device.error
        if error:
            raise RuntimeError(f"ptycho source generation failed: {error}; see " + recipe_log)
        effective = json.loads(device.effective)
        if effective and float(effective["photons"]) == expected:
            return device.median_bytes, device.ratio, device.band_share
        time.sleep(1)
    raise TimeoutError(f"arm did not apply photons={expected}; see {recipe_log}")

before = float(device.photons)
arm()
baseline = wait_effective(before)
after = before * 2 if before else 1
device.photons = after
if float(device.photons) != after:
    raise AssertionError(f"Tango photons read-back did not accept {after}")
arm()
changed = wait_effective(after)
if changed[0] == baseline[0]:
    raise AssertionError(f"median_bytes did not change after arm: {baseline[0]} -> {changed[0]}")
print(f"ptycho-sim-check: photons {before:g} -> {after:g}; median_bytes "
      f"{baseline[0]:g} -> {changed[0]:g}; ratio {baseline[1]:.3f} -> {changed[1]:.3f}; "
      f"band_share {baseline[2]:.5f} -> {changed[2]:.5f}")
PY
if ((control_status)); then
    tail -n 50 "$tmp/control.log" >&2
    tail -n 50 "$recipe_log" >&2
    exit "$control_status"
fi
cat "$tmp/control.log"
detector_address=$(sed -n 's/^PTYCHO_HTTP=//p' "$tmp/control.log" | tail -n 1)
if [[ -z $detector_address ]]; then
    echo "ptycho-sim-check: Tango control check did not report the simulator REST address" >&2
    exit 1
fi

if [[ $scan == yes ]]; then
    echo "ptycho-sim-check: running a short front scan ($scan_frames frames at ${period}s)"
    pixi run -e cuda python blocks/control/eiger_scan.py --detector "$detector_address" \
        --wait-for demo/ptycho-sim/front --frames "$scan_frames" --period "$period"
    scan_end=$((SECONDS + 60))
    while ((SECONDS < scan_end)) && ! grep -q "^${scan_frames} images," "$recipe_log"; do
        if grep -Eq ' MISSING| TOO LARGE| MALFORMED' "$recipe_log"; then
            echo "ptycho-sim-check: front reported a missing, oversized, or malformed frame:" >&2
            grep -E ' MISSING| TOO LARGE| MALFORMED' "$recipe_log" >&2
            exit 1
        fi
        sleep 1
    done
    if ! grep -q "^${scan_frames} images," "$recipe_log"; then
        echo "ptycho-sim-check: front did not report all $scan_frames scan frames within 60 s:" >&2
        tail -n 50 "$recipe_log" >&2
        exit 1
    fi
    grep "^${scan_frames} images," "$recipe_log" | tail -n 1
fi

echo "ptycho-sim-check: all checks passed"
