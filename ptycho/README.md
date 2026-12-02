# Live ptychography

An EIGER detector scans a sample. The picture of the sample appears while the scan is still running.

```mermaid
flowchart LR
    simulator["EIGER simulator"] -->|Stream V2| eiger -->|every| solver
    eiger & solver -.->|latest| view
```

`eiger` receives DECTRIS Stream V2, decodes the region around the beam and attaches the position of
the sample to each frame. `solver` reconstructs the sample on the GPU and publishes the picture.

## Run

```sh
pixi run -e ptycho ptycho
```

Open <http://127.0.0.1:8765>. The first scan starts at once. The terminal prints the command that
starts another scan. The first scan resolves only after its end, because the beam is unknown. Later
scans start from the beam of the last one, and the picture builds up as the scan moves.

A CUDA GPU is required for a live picture. The detector simulator and its Python environment are
expected in `~/repo/basler-ucx/eiger-simulator`, and the data in
`~/repo/ucx-tango/testdata/nanomax-ptycho-eiger2x4m`. The options `--simulator` and `--data` change
this.

## Read

| File | Contents |
|---|---|
| [eiger.py](eiger.py) | The detector device |
| [solver.py](solver.py) | The device that runs the reconstruction |
| [epie.py](epie.py) | The reconstruction, without Tango |
| [scan.py](scan.py) | The commands that a control system sends to the detector |
| [simulator.py](simulator.py) | Sets up the EIGER simulator |

## Behaviour

**Pressure.** The solver copies each frame to the GPU and releases it. It does not hold the detector
up. A new scan interrupts the refinement of the last one.

**Lost images.** A detector does not wait. If the detector device cannot keep up, images are lost
before tango-ucx sees them. The device counts them and prints `MISSING`.

## Credit

The data are by Maik Kahnt, MAX IV Laboratory, under CC BY 4.0.
[NanoMAX example dataset, ptychography on siemens stars, EH1](https://zenodo.org/records/18241822).
