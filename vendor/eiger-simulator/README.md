# Eiger simulator

A DECTRIS EIGER simulator for full-frame, single-trigger (`ints`) acquisitions
over SIMPLON HTTP and ZeroMQ.

| Model option | Width × height | SIMPLON API |
| --- | ---: | --- |
| `eiger-9m` (default) | 3110 × 3269 | 1.6.0 |
| `eiger-16m` | 4150 × 4371 | 1.6.0 |
| `eiger2-16m` | 4148 × 4362 | 1.8.0 |

The EIGER2 profile supports Stream V1 (`format=legacy`, port 9999) and Stream V2
(`format=cbor`, port 31001). Stream V2 supports a single threshold for HDF5
replay and two thresholds plus their difference for synthetic images.
Detector-side file writing and monitor images are outside the simulator's scope.

## Installation

From the repository root, install in a virtual environment. Python 3.13 was
used to verify this version.

```sh
uv venv
uv pip install -e '.[client]'
```

## Run a 16M acquisition over Stream V1

Start the simulator with synthetic 16-bit test images.

```sh
.venv/bin/eiger-simulator --model eiger2-16m
```

Use `--model eiger-16m` for the first-generation EIGER X 16M. For HDF5 replay,
add `--dataset /path/to/master.h5`. The master should contain image stacks under
`/entry/data`, including external links to data files. The arrays must match the
selected model. The simulator preserves the dataset's unsigned pixel width and
normalizes byte order to little-endian on the wire. Directories containing old
`*.lz4.pickle` and `*.bslz4.pickle` files still work with 16-bit images of the
selected model. Only use trusted pickle caches.

The HTTP server defaults to port 8000. Initialize the detector, then start a
ZeroMQ PULL client before arming. The included receiver decodes frames as they
arrive on port 9999.

```sh
api=http://127.0.0.1:8000/detector/api/1.8.0
curl -fsS -X PUT "$api/command/initialize"
.venv/bin/python examples/zmq_pull.py
```

From another terminal, arm and trigger a three-frame series. Use `1.6.0` in
the URL if you started the first-generation model.

```sh
api=http://127.0.0.1:8000/detector/api/1.8.0
curl -fsS -X PUT -H 'Content-Type: application/json' -d '{"value":3}' "$api/config/nimages"
curl -fsS -X PUT -H 'Content-Type: application/json' -d '{"value":0.05}' "$api/config/count_time"
curl -fsS -X PUT -H 'Content-Type: application/json' -d '{"value":0.10}' "$api/config/frame_time"
curl -fsS -X PUT "$api/command/arm"
curl -fsS -X PUT "$api/command/trigger"
```

The server preloads compressed payloads up to `--max-memory` and cycles through
them for longer acquisitions. Synthetic frames are deterministic and compress
readily. Use representative HDF5 data when measuring network and decoding
throughput. Use `--default-compression lz4` to start with plain LZ4. See
`eiger-simulator --help` for the remaining options.

## Run a 16M acquisition over Stream V2

Start the same `eiger2-16m` profile, connect one ZeroMQ PULL receiver to port
31001, and configure the stream. Lima2's DECTRIS control plugin sends the
stream configuration automatically. To drive it by hand, use:

```sh
api=http://127.0.0.1:8000/detector/api/1.8.0
stream=http://127.0.0.1:8000/stream/api/1.8.0
curl -fsS -X PUT "$api/command/initialize"
curl -fsS -X PUT -H 'Content-Type: application/json' \
  -d '{"mode":{"value":"enabled"},"format":{"value":"cbor"}}' "$stream/config"
curl -fsS -X PUT -H 'Content-Type: application/json' -d '{"value":2}' "$api/config/nimages"
curl -fsS -X PUT "$api/command/arm"
curl -fsS -X PUT "$api/command/trigger"
curl -fsS -X PUT "$api/command/disarm"
```

The receiver gets a CBOR `start` at arm, an `image` per exposure, and an `end`
at disarm, cancel, or abort. Enable the synthetic second threshold and difference
before arming with `PUT` to `config/threshold/2/mode` and
`config/threshold/difference/mode`, each with `{"value":"enabled"}`. For frame
index `i` and pixel `(x, y)`, threshold 1 is `x + 3*y + i`. Threshold 2 is
threshold 1 divided by two with integer rounding down. The difference is their
subtraction. The simulator cycles through four generated exposures.

### Test with Lima2

[`examples/lima2_smoke.cpp`](examples/lima2_smoke.cpp) runs the real Lima2 DECTRIS
control and receiver in two MPI ranks. It checks the geometry, pixel type, frame
IDs, every decoded pixel, and the end of the series. Use the Lima2 DECTRIS
development headers and shared libraries, an MPI C++ compiler with Boost.MPI,
ZeroMQ, and the DECTRIS native compression library. With the headers and
libraries available under `$LIMA2_PREFIX`, build and run it from the repository
root.

```sh
mpicxx -std=c++20 -O2 -I"$LIMA2_PREFIX/include" examples/lima2_smoke.cpp \
  -L"$LIMA2_PREFIX/lib" -Wl,-rpath,"$LIMA2_PREFIX/lib" -Wl,--no-as-needed \
  -llima2_dectris_ctrl -llima2_dectris_recv -lboost_mpi -lfmt \
  -ldectris_compression -lzmq -o /tmp/lima2-smoke
mpirun -n 2 /tmp/lima2-smoke 127.0.0.1 8000 31001 2
```

Set the final argument to `1` for a single-threshold run, or `difference` for
Lima2's difference mode. Restart the simulator
with `--default-compression lz4` to exercise the other Stream V2 codec.

## Client and tests

The optional `[client]` extra installs dependencies for the Python SIMPLON
client, `eigersim.client.Eiger`. It discovers the API version automatically.

Run the HTTP and ZeroMQ integration tests from the repository root.

```sh
OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v
```

[Upstream benchmark results](docs/benchmarks.md) cover the original 9M simulator.
