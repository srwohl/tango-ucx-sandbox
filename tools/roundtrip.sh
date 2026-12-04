#!/usr/bin/env bash
# The round trip between two hosts: EIGER frames compressed from the detector host's memory, decoded on
# the GPU host's GPU, and back decoded into the detector host's GPU, where a meter measures their rate.
#
# From a workstation, tango-ucx-benchmarks' roundtrip.py runs both, with one password. By hand: on the
# detector host (hpcnode080) first; once it says the front runs, on the GPU host (hpcnode089):
#
#   tools/roundtrip.sh run                                front, meter, one scan; then all stop
#   tools/roundtrip.sh run --frames 5000 --period 0.001 --size 4148x4362 --scans 3
#   tools/roundtrip.sh run --hold                         and keep running, for the live views
#   tools/roundtrip.sh decode hpcnode080                  the decoder, in the database `run` started
#
# `run` waits up to 15 minutes for the decoder. Ctrl-C the decoder after each run and start it again in
# the next: the database is the run's. A 16M frame is 70 MB decoded; the GPU host can send back only its
# middle 512 x 512 with `decode hpcnode080 --roi 1925,1818,512`.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$here"
if [[ -z ${DEPLOY_ROOT:-} && -f ../deploy.env ]]; then
    # shellcheck source=/dev/null
    source ../deploy.env
fi
export UCX_NET_DEVICES=${UCX_NET_DEVICES:-mlx5_0:1,mlx5_1:1}
port=${ROUNDTRIP_PORT:-10000}  # of the shared Tango database

usage() {
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//' >&2
    exit 2
}

# Waits until the Tango device $1 is running, for at most $2 seconds. The code is an argument, not input:
# a command started with its input closed must still run it.
wait_for() {
    pixi run -e cuda python -c '
import os, socket, sys, time, tango
name, end = sys.argv[1], time.monotonic() + float(sys.argv[2])
database = os.environ["TANGO_HOST"]
host, port = database.rsplit(":", 1)
while time.monotonic() < end:
    try:
        socket.create_connection((host, int(port)), timeout=2).close()
        if tango.Database().get_device_exported(name).value_string:
            sys.exit(0)
    except (OSError, tango.DevFailed):
        pass
    time.sleep(1)
sys.exit(f"{name} is not running at TANGO_HOST={database} after {sys.argv[2]} s")
' "$1" "$2"
}

# What an earlier run left on this host, if it did not stop: its database holds the port, its devices their
# names, its simulator and live views their ports. Their command lines say what they are.
LEFT="run\.py roundtrip-|demo roundtrip-|demo-roundtrip-|tango_database\.py|eiger_simulator\.py --http 127\.0\.0\.1:18080|view/view\.py 876[56] "

leftovers() {
    pgrep -u "$(id -un)" -f "$LEFT" | grep -vx "$$" || true
}

clean() {
    local pids
    pids=$(leftovers)
    [[ -n $pids ]] || return 0
    echo "roundtrip: stopping what an earlier run left on $(hostname -s):"
    # shellcheck disable=SC2086
    ps -o pid=,pgid=,etime=,args= -p "$(echo $pids | tr ' ' ',')" | cut -c1-160 | sed 's/^/    /'
    # shellcheck disable=SC2086
    kill -TERM $pids 2>/dev/null || true
    sleep 3
    pids=$(leftovers)
    # shellcheck disable=SC2086
    [[ -z $pids ]] || kill -KILL $pids 2>/dev/null || true
}

decode() {
    (($# >= 1)) || usage
    local db=$1 roi=""
    shift
    while (($#)); do
        case $1 in
            --roi) roi=$2; shift ;;
            *) usage ;;
        esac
        shift
    done
    clean
    export TANGO_HOST=$db:$port CUDA_DEVICE_ORDER=PCI_BUS_ID
    # In a process group of its own, so that a TERM here reaches pixi and the launcher in it.
    setsid pixi run -e cuda demo roundtrip-decode ${roi:+--set "decode.roi=\"$roi\""} &
    local group=$!
    trap 'kill -TERM -- "-$group" 2>/dev/null || true' INT TERM
    wait "$group" || wait "$group" || true
}

run() {
    local frames=2000 period=0.005 size="" scans=1 hold=no
    while (($#)); do
        case $1 in
            --frames) frames=$2; shift ;;
            --period) period=$2; shift ;;
            --size) size=$2; shift ;;
            --scans) scans=$2; shift ;;
            --hold) hold=yes ;;
            *) usage ;;
        esac
        shift
    done
    clean
    local logs
    logs=$(mktemp -d "${TMPDIR:-/tmp}/roundtrip-XXXXXX")
    export TANGO_HOST=$(hostname -f):$port
    local groups=()
    # Each part in a process group of its own, so that one TERM reaches pixi and the launcher in it, and
    # the launcher stops its devices.
    stop() {
        local group
        for group in "${groups[@]}"; do kill -TERM -- "-$group" 2>/dev/null || true; done
        wait 2>/dev/null || true
    }
    trap stop EXIT
    trap 'exit 130' INT TERM

    setsid pixi run -e cuda demo roundtrip-front --share "$port" \
        ${size:+--set "detector.size=\"$size\""} >"$logs/front.log" 2>&1 &
    groups+=($!)
    wait_for demo/roundtrip-front/front 300 || { tail -n 30 "$logs/front.log"; exit 1; }
    echo "roundtrip: the front runs, TANGO_HOST=$TANGO_HOST, logs in $logs. Waiting for the decoder; on the GPU host:"
    echo "    tools/roundtrip.sh decode $(hostname -f)"
    wait_for demo/roundtrip-decode/decode 900 || exit 1
    setsid pixi run -e cuda demo roundtrip-back --port 8766 >"$logs/back.log" 2>&1 &
    groups+=($!)
    wait_for demo/roundtrip-back/meter 300 || { tail -n 30 "$logs/back.log"; exit 1; }
    sleep 2  # the meter follows the decoder once it runs

    echo "roundtrip: $scans scan(s) of $frames frames, $period s apart${size:+, $size}"
    pixi run -e cuda python blocks/control/eiger_scan.py --detector 127.0.0.1:18080 \
        --frames "$frames" --period "$period" --scans "$scans"
    # The meter reports each series as it ends: a line "meter: N frames, K out of order, R frames/s".
    local end=$((SECONDS + 120))
    while (($(grep -c '^meter:' "$logs/back.log" || true) < scans)) && ((SECONDS < end)); do
        sleep 1
    done
    if ! grep '^meter:' "$logs/back.log"; then
        echo "roundtrip: the meter reported nothing. The last lines of each part:" >&2
        tail -n 20 "$logs/front.log" "$logs/back.log" >&2
        exit 1
    fi
    echo "roundtrip: logs in $logs"
    if [[ $hold == yes ]]; then
        # The live views stay, at 127.0.0.1:8765 (front) and :8766 (meter), until Ctrl-C or a TERM.
        echo "roundtrip: holding, for the live views; Ctrl-C ends it"
        while true; do sleep 1; done
    fi
}

(($#)) || usage
role=$1
shift
case $role in
    decode) decode "$@" ;;
    run) run "$@" ;;
    *) usage ;;
esac
