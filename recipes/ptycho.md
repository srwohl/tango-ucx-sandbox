# Live ptychography

An EIGER detector scans a sample. The picture of the sample appears while the scan is still running.

```mermaid
flowchart LR
    simulator["EIGER simulator"] -->|Stream V2| front -->|every| decode -->|every| positions -->|every| solver
    scan -.->|Arm| panda["PandA replay"] -.->|Rows| positions
    scan -.->|arm, trigger| simulator
    front & decode & positions & solver -.->|latest| view
```

`front` receives DECTRIS Stream V2 and publishes the images still compressed. `decode` keeps the
region around the beam, and `positions` attaches the position of the sample to each frame, which it reads
from the PandA as a control system would. `scan` arms the PandA with each series of the detector, and the
PandA sends the positions while the scan runs. `solver`
reconstructs the sample on the GPU and publishes the picture. All but the solver are the same blocks as
in the [eiger](eiger.toml) recipe.

## Run

```sh
pixi run -e cuda demo ptycho
pixi run -e cuda demo ptycho --set scan.scans=3     # three scans, one after another
```

Open <http://127.0.0.1:8765>. The first scan starts at once. It resolves only after its end, because
the beam is unknown. Later scans start from the beam of the last one, and the picture builds up as the
scan moves.

A CUDA GPU is required for a live picture. The data are expected in
`../testdata/nanomax-ptycho-eiger2x4m`; `--set detector.data=DIR` changes this.

## Read

| File | Contents |
|---|---|
| [ptycho.toml](ptycho.toml) | The recipe |
| [../blocks/sources/eiger_simulator.py](../blocks/sources/eiger_simulator.py) | Sets up the EIGER simulator, which is not a device |
| [../blocks/sources/eiger_stream.py](../blocks/sources/eiger_stream.py) | The detector's front device |
| [../blocks/transforms/bslz4_decode.py](../blocks/transforms/bslz4_decode.py) | Decodes a region of each image |
| [../blocks/sources/panda_replay.py](../blocks/sources/panda_replay.py) | The PandA position system, replayed |
| [../blocks/transforms/positions.py](../blocks/transforms/positions.py) | Attaches the sample positions |
| [../blocks/compute/ptycho_solver.py](../blocks/compute/ptycho_solver.py) | The device that runs the reconstruction |
| [../blocks/compute/epie.py](../blocks/compute/epie.py) | The reconstruction, without Tango |
| [../blocks/control/eiger_scan.py](../blocks/control/eiger_scan.py) | The commands that a control system sends to the detector and the PandA |

## Behaviour

**Pressure.** The solver copies each frame to the GPU and releases it. It does not hold the detector
up. A new scan interrupts the refinement of the last one.

**Positions come late.** A real PandA sends its captured positions in blocks, so a frame often comes
before its position. `positions` then holds the frame, and with it the frames behind it, until the
position arrives. The PandA's `flush_ms` in the live view sets how long it gathers positions before it
sends them: the higher it is, the more the frames wait.

**Lost images.** A detector does not wait. If the front device cannot keep up, images are lost
before tango-ucx sees them. The device counts them and prints `MISSING`.

## Credit

The data are by Maik Kahnt, MAX IV Laboratory, under CC BY 4.0.
[NanoMAX example dataset, ptychography on siemens stars, EH1](https://zenodo.org/records/18241822).
