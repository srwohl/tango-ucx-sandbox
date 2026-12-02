import logging

import click
import uvicorn

from .web import app, Detector
from .config import DETECTOR_MODELS


@click.command()
@click.option(
    "--zmq-v2",
    default="tcp://*:31001",
    help="Bind the EIGER2 Stream V2 socket.",
    show_default=True,
)
@click.option(
    "--host",
    type=str,
    default="0.0.0.0",
    help="Bind the HTTP server to this host.",
    show_default=True,
)
@click.option(
    "--port",
    type=int,
    default=8000,
    help="Bind the HTTP server to this port.",
    show_default=True,
)
@click.option(
    "--zmq",
    type=str,
    default="tcp://*:9999",
    help="Bind ZMQ socket",
    show_default=True,
)
@click.option(
    "--model",
    type=click.Choice(list(DETECTOR_MODELS)),
    default="eiger-9m",
    help="Detector geometry and SIMPLON API version.",
    show_default=True,
)
@click.option(
    "--dataset",
    type=click.Path(exists=True),
    default=None,
    help="HDF5 master file or legacy cache directory. Defaults to synthetic images.",
)
@click.option(
    "--max-memory",
    type=click.IntRange(min=1),
    default=1_000_000_000,
    help="Maximum compressed replay payloads to keep in memory (bytes).",
    show_default=True
)
@click.option(
    "--log-level",
    type=click.Choice(['critical', 'error', 'warning', 'info',
                       'debug', 'trace'], case_sensitive=False),
    default='info',
    help="Show only logs with priority LEVEL or above",
    show_default=True
)
@click.option(
    "--default-compression",
    type=click.Choice(['bslz4', 'lz4']),
    default='bslz4',
    help="Default compression",
    show_default=True
)
def main(host: str, port: int, zmq: str, zmq_v2: str, dataset: click.Path, max_memory: int,
         log_level: str, default_compression: str, model: str):
    fmt = '%(threadName)-10s %(asctime)-15s %(levelname)-5s %(name)s: %(message)s'
    logging.basicConfig(level='DEBUG' if log_level == 'trace' else log_level.upper(),
                        format=fmt)
    detector = Detector(zmq_bind=zmq, zmq_v2_bind=zmq_v2, dataset=dataset,
                        max_memory=max_memory, model=model)
    detector.config['compression']['value'] = default_compression
    app.detector = detector
    try:
        uvicorn.run(app, host=host, port=port, log_level=log_level)
    finally:
        detector.close()


if __name__ == '__main__':
    main()
