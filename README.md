# tango-ucx pipeline

A small, complete image pipeline that uses [tango-ucx](https://github.com/srwohl/tango-ucx).
It is meant to be read, run and copied. The same few lines serve three cases.

| Case | Source | Command |
|---|---|---|
| Beam tracking | a simulated camera | `pixi run demo` |
| Beam tracking | a Basler camera under LimaCCDs | `pixi run demo --set camera.device=DEVICE` |
| Beam tracking, stages on the GPU | a simulated camera | `pixi run -e cuda demo beam-gpu` |
| Work sharing | opaque test frames, three pullers | `pixi run demo pull` |
| EIGER front, decoders as pullers | a simulated EIGER2 over Stream V2 | `pixi run demo eiger` |
| EIGER, decoded on the GPU | a simulated EIGER2 over Stream V2 | `pixi run -e cuda demo eiger-gpu` |
| EIGER to HDF5, two writers as pullers | a simulated EIGER2 over Stream V2 | `pixi run demo eiger-hdf5` |
| [Live ptychography](recipes/ptycho.md) | an EIGER detector over Stream V2 | `pixi run -e cuda demo ptycho` |
| Live ptychography of Cu2O nanocubes, scan after scan, positions from a PandA | an EIGER2 replaying PETRA III scans | `pixi run -e cuda demo ptycho-cu2o` |

```mermaid
flowchart LR
    camera -->|every| correct -->|every| bin -->|every| track
    camera & correct & bin -.->|latest| view
```

Each box is a separate Python program. `camera`, `correct`, `bin` and `track` are Tango devices.
The first three publish images. `track` and `view` only subscribe.

## Run

Linux x86-64 and [Pixi](https://pixi.sh) 0.83 or later are required.

```sh
pixi run demo
```

The first run installs the dependencies and builds a small C++ library. Open
<http://127.0.0.1:8765> for the live view. The terminal shows the tracker's report. Ctrl-C stops
everything.

| Command | Effect |
|---|---|
| `pixi run demo` | Runs the pipeline of [recipes/beam.toml](recipes/beam.toml) |
| `pixi run demo --set track.delay_ms=60` | Makes the tracker slower than the camera; also a slider in the live view |
| `pixi run demo --cpp` | Runs the C++ stages instead of the Python ones |
| `pixi run demo RECIPE` | Runs another recipe of [recipes/](recipes) |
| `pixi run test` | Checks that no frame is lost, also with a slow tracker |

## Watch

The live view shows every device with its newest image, its source slots and its receive ring.
Frames fly from the slots of one device to the ring of the next, and Credit returns. Both come from
the event trace of tango-ucx. A red border marks a device that waits for a subscriber.

Raise the **bin delay** above 20 ms. The receive ring of `bin` fills, then the ring of `correct`, and
then the camera waits. No frame is lost. The browser may be opened at any time and never slows the
pipeline.

A program shows a text and a path in its own box with one call.

```python
device.show("120 frames, 0 gaps", points=path)
```

A camera that runs elsewhere shows its image and frame count. Its slots are not visible, because its
trace is on the other side.

## Use a real camera

```sh
TANGO_HOST=beamline:10000 pixi run demo --set camera.device=my/basler/camera --budget 64
```

The camera must publish 16-bit images through tango-ucx. The pipeline registers its own devices
under `demo/beam` in that Tango database and removes them when it stops. It does not touch the
camera. Start the pipeline first and the acquisition second. For LimaCCDs, set `ucx_start_every`
to 1 so that the acquisition waits for the pipeline.

## Read

| File | Contents |
|---|---|
| [blocks/transforms/stage.py](blocks/transforms/stage.py) | The two processing stages. Start here. |
| [blocks/sources/camera.py](blocks/sources/camera.py) | The simulated camera |
| [blocks/sinks/track.py](blocks/sinks/track.py) | A device that subscribes to every frame and publishes nothing |
| [view/](view) | The live view. Its images come from `latest` subscriptions. |
| [recipes/beam.toml](recipes/beam.toml) | The list of devices and their settings |
| [run.py](run.py) | Runs a recipe |
| [blocks/transforms/stage.cpp](blocks/transforms/stage.cpp) | The same stages in C++ |
| [device/](device) | The library behind `pipe`. Reading it is not necessary. |

A device is one function. It runs once per series of frames.

```python
def series(pipe):
    for image, fields in pipe.frames("demo/camera/1"):
        pipe.publish(image * 2, fields)

device.serve(series, "Stage")
```

`image` is a NumPy array. `fields` is a dictionary of numbers that travel with the image, such as
the frame number. A stage may add its own fields.

## Ideas in the code

**Delivery.** `every` gives a subscriber all frames in order. `latest` gives it the newest frame
and skips the rest. `pull` shares the frames among a set of pullers, `range` frames at a turn. A
recipe chooses the delivery of a device with `delivery` and `range`; the block itself only calls
`pipe.frames(upstream)`.

**Memory.** A device works in host memory unless a recipe sets `memory = "cuda:0"`. Then its frames
arrive in GPU memory as CuPy arrays and it publishes from GPU memory; UCX moves frames between GPUs
with CUDA IPC. `device.array_module(image)` gives NumPy or CuPy, so one block runs on either, as
`blocks/transforms/stage.py` does in [recipes/beam-gpu.toml](recipes/beam-gpu.toml). A block may
publish a NumPy or a CuPy array whatever its memory; the library copies where needed. Opaque frames
too: compressed bytes can arrive in GPU memory and be published from it.

**Settings.** A block declares the numbers that may change while it runs, and reads them again for
each frame:

```python
device.serve(series, "Camera", settings={"fps": (50, 1, 200, "frames per second")})
...
time.sleep(1 / pipe.setting("fps"))
```

Each becomes a writable Tango attribute and a slider in the live view. A recipe key of the same name
sets the first value. Every device also has `delay_ms`, extra time per frame: try it on a stage to see
pressure travel back to the camera.

**Opaque frames.** `pipe.publish_bytes(data, fields, limit)` publishes bytes of any length up to
`limit`, such as a compressed image. A subscriber receives each as a byte array of its length.

**Pressure.** An `every` subscriber that falls behind fills its receive ring. `publish` in the
device before it then waits, and so on up to the camera. No frame is lost. The live view shows
it happen.

**Fields.** The camera attaches the frame number and the true beam position to each image. The
tracker uses them to detect lost frames and to measure its error.

## Change

To change the processing, edit `correct` or `bin` in `blocks/transforms/stage.py` and run `pixi run demo` again. A
mistake stops the pipeline and prints the Python error.

To add a stage, write its function in `blocks/transforms/stage.py`, add it to `TRANSFORMS`, and add a
section to [recipes/beam.toml](recipes/beam.toml). Every key of a section other than `block`, `device`, `show`
and `publishes` becomes a Tango property of the device. `--set SECTION.KEY=VALUE` changes one for a run.
`instances = N` starts N devices of a section, such as pullers. A device waits for all its `every` and
`pull` subscribers before a series starts; the launcher counts them into `start_every`.

To use larger images, pass a larger `--budget`. NumPy limits the
frame rate. `blocks/transforms/stage.cpp` is the next step when it is too slow.
