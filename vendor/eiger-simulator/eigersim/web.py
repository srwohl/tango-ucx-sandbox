import enum
import hashlib
import json
import queue
import asyncio
import logging
import pathlib
import threading
from functools import partial

from typing import List

import zmq
import numpy

from fastapi import FastAPI, Request, Body, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import config, stream_v2
from .dataset import frames_iter
from .tool import utc_str
from .acquisition import acquire, send_legacy_image


log = logging.getLogger('eigersim.web')


class Version(str, enum.Enum):
    v1_6_0 = '1.6.0'
    v1_8_0 = '1.8.0'


class ZMQChannel:

    def __init__(self, address='tcp://*:9999', context=None, timeout=0.5, queue_size=0):
        self.address = address
        self.context = context or zmq.Context.instance()
        self.sock = None
        self.task = None
        self.stopping = threading.Event()
        self.queue_size = queue_size
        if timeout in (None, 0):
            timeout = 0
        else:
            timeout = -1 if timeout < 0 else int(timeout * 1000)
        self.timeout = timeout

    def loop(self):
        sock = self.sock
        while not self.stopping.is_set():
            parts = self.queue.get()
            if parts is None:
                break
            try:
                if len(parts) > 1:
                    sock.send_multipart(parts, copy=False)
                else:
                    sock.send(parts[0], copy=False)
            except zmq.ZMQError as err:
                log.error('Error sending ZMQ message: %r', err)

    def initialize(self):
        self.close()
        self.sock = self.context.socket(zmq.PUSH)
        self.sock.sndtimeo = self.timeout
        self.sock.linger = 0
        if self.queue_size:
            self.sock.sndhwm = self.queue_size
        self.sock.bind(self.address)
        self.queue = queue.Queue(self.queue_size)
        self.stopping.clear()
        self.task = threading.Thread(target=self.loop)
        self.task.daemon = True
        self.task.start()

    def send(self, *parts):
        self.queue.put(parts)

    def close(self):
        if self.task:
            self.stopping.set()
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass
            self.task.join()
            self.task = None
        if self.sock:
            log.warning('closing')
            self.sock.close()
            self.sock = None


class Detector:

    def __init__(self, zmq_bind='tcp://*:9999', dataset=None, max_memory=1_000_000_000,
                 model='eiger-9m', zmq_v2_bind='tcp://*:31001'):
        self.dataset = dataset
        self.max_memory = max_memory
        self.zmq_bind = zmq_bind
        self.zmq_v2_bind = zmq_v2_bind
        self.zmq = None
        self.zmq_v2 = None
        self.v2_series = None
        _, width, height, self.version = config.DETECTOR_MODELS[model]
        self.shape = (height, width)
        self.bit_depths = (8, 16, 32) if model == 'eiger2-16m' else (16, 32)
        self.config = config.detector_config(model)
        self.status = config.detector_status()
        self.monitor = {
            'config': config.monitor_config(),
            'status': config.monitor_status()
        }
        self.stream = {
            'config': config.stream_config(),
            'status': config.stream_status()
        }
        if self.version == '1.8.0':
            self.stream['config']['format'] = config.Str('legacy', allowed_values=['legacy', 'cbor'])
            self.config.update({
                'eiger_fw_version': config.StrR('simulator'),
                'mask_to_zero': config.Bool(False),
                'trigger_start_delay': config.Float(0.0, min=0.0, max=0.0, unit='s'),
                'threshold/1/energy': self.config['threshold_energy'],
                'threshold/1/mode': config.Str('enabled', allowed_values=['enabled']),
                'threshold/2/energy': config.Float(8500.0, unit='eV'),
                'threshold/2/mode': config.Str('disabled', allowed_values=['enabled', 'disabled']),
                'threshold/difference/mode': config.Str('disabled', allowed_values=['enabled', 'disabled']),
                'threshold/difference/lower_threshold': config.Int(1, min=1, max=1),
                'threshold/difference/upper_threshold': config.Int(2, min=2, max=2),
            })
            self.status.update({
                'temperature': config.FloatR(22.1),
                'humidity': config.FloatR(7.45),
                'high_voltage/state': config.StrR('ready'),
            })
        self.system = {
            'status': config.system_status()
        }
        self.filewriter = {
            'config': config.filewriter_config()
        }
        self.series = 0
        self.acquisition = None
        self.stop_acquisition = None
        self.frames = []
        self.loaded_format = None
        self.armed = False
        self.triggered = False

    async def acquire(self, cancel, count_time=None):
        if count_time is None:
            count_time = self.config['count_time']['value']
        nb_frames = self.config['nimages']['value']
        frame_time = max(count_time, self.config['frame_time']['value'])
        send_image = None
        if self.v2_series is not None:
            send_image = self.v2_series.image
        elif self.stream_enabled:
            send_image = partial(send_legacy_image, series=self.series, channel=self.zmq,
                                 appendix=self.stream['config']['image_appendix']['value'])
        loop = asyncio.get_running_loop()
        result = loop.run_in_executor(
            None, acquire, count_time, frame_time, nb_frames, self.series,
            self.frames, send_image, cancel)
        await result

    def _build_dataset(self):
        total_size = 0
        frames = []
        compression, stream_format, channels = self.replay_format
        for payloads, dtype in frames_iter(self.dataset, self.shape, compression, self.bit_depths,
                                           channels, stream_format):
            size = sum(map(len, payloads.values()))
            if total_size + size > self.max_memory:
                if not frames:
                    raise ValueError(f'First compressed frame needs {size} bytes, '
                                     f'but --max-memory is {self.max_memory}')
                break
            bits = dtype.itemsize * 8
            if stream_format == 'cbor':
                frames.append(stream_v2.image_data(payloads, self.shape, bits, compression))
            else:
                payload = payloads['threshold_1']
                encoding = 'lz4<' if compression == 'lz4' else f'bs{bits}-lz4<'
                description = dict(htype='dimage_d-1.0', encoding=encoding,
                                   shape=self.shape[::-1], type=dtype.name, size=len(payload))
                frames.append((zmq.Frame(payload), json.dumps(description).encode(),
                               hashlib.md5(payload).hexdigest()))
            total_size += size
        if not frames:
            raise ValueError(f'No {compression} image frames found in {self.dataset}')
        log.info('Loaded %d frames in %.1f MB', len(frames), total_size * 1e-6)
        self.frames = frames
        self.config['bit_depth_image']['value'] = bits
        self.loaded_format = self.replay_format

    @property
    def replay_format(self):
        compression = self.config['compression']['value']
        stream_format = self.stream['config'].get('format', {'value': 'legacy'})['value']
        channels = ('threshold_1',)
        if stream_format == 'cbor':
            if self.config['threshold/2/mode']['value'] == 'enabled':
                channels += ('threshold_2',)
            if self.config['threshold/difference/mode']['value'] == 'enabled':
                if len(channels) != 2:
                    raise HTTPException(400, 'Difference images require both thresholds')
                if (self.config['threshold/difference/lower_threshold']['value'],
                    self.config['threshold/difference/upper_threshold']['value']) != (1, 2):
                    raise HTTPException(400, 'Only thresholds 1 and 2 can form a difference image')
                channels += ('difference',)
            if len(channels) > 1 and self.dataset is not None:
                raise HTTPException(400, 'Multiple thresholds require synthetic input')
        return compression, stream_format, channels

    def _load_dataset(self):
        try:
            self._build_dataset()
        except (OSError, ValueError) as error:
            raise HTTPException(400, str(error)) from error

    async def initialize(self):
        log.info('[START] initialize')
        if self.armed:
            raise HTTPException(409, 'Disarm before initializing')
        self._load_dataset()
        self.status['state']['value'] = 'initialize'
        log.info('[START] initialize: ZMQ')
        self.close()
        channels = {'zmq': self.zmq_bind}
        if self.version == '1.8.0':
            channels['zmq_v2'] = self.zmq_v2_bind
        try:
            for name, address in channels.items():
                channel = ZMQChannel(address, queue_size=4 if name == 'zmq_v2' else 0)
                setattr(self, name, channel)
                channel.initialize()
        except zmq.ZMQError:
            self.close()
            self.status['state']['value'] = 'error'
            raise
        log.info('[ END ] initialize: ZMQ')
        self.status['state']['value'] = 'ready'
        log.info('[ END ] initialize')

    def close(self):
        for channel in (self.zmq, self.zmq_v2):
            if channel is not None:
                channel.close()
        self.zmq = self.zmq_v2 = None

    async def arm(self):
        if self.zmq is None:
            raise HTTPException(409, 'Initialize before arming')
        if self.armed:
            raise HTTPException(409, 'Detector is already armed')
        if (self.config['trigger_mode']['value'] != 'ints'
                or self.config['ntrigger']['value'] != 1):
            raise HTTPException(400, 'The simulated detector supports a single internal trigger')
        if self.loaded_format != self.replay_format:
            self._load_dataset()
        self.series += 1
        self.armed = True
        self.triggered = False
        self.stream['status']['state']['value'] = 'armed'
        self.stream['status']['dropped']['value'] = 0
        self.config['data_collection_date']['value'] = utc_str()
        if self.stream_enabled:
            _, stream_format, channels = self.loaded_format
            if stream_format == 'cbor':
                cfg = {key: entry['value'] for key, entry in self.config.items()}
                stream_cfg = {key: entry['value'] for key, entry in self.stream['config'].items()}
                self.v2_series = stream_v2.Series(self.zmq_v2, self.series, cfg, stream_cfg,
                                                  self.shape, channels)
                self.v2_series.start()
            else:
                await self.send_global_header_data(series=self.series)
        return self.series

    async def disarm(self):
        if self.acquisition:
            self.stop_acquisition.set()
            await asyncio.shield(self.acquisition)
        if self.armed:
            await self._finish_series()
        return self.series

    async def cancel(self):
        return await self.disarm()

    async def abort(self):
        return await self.disarm()

    def trigger(self, count_time=None):
        if not self.armed:
            raise HTTPException(409, 'Arm before triggering')
        if self.triggered:
            raise HTTPException(409, 'This series has already been triggered')
        self.triggered = True
        if self.v2_series is not None:
            self.v2_series.begin()
        self.stop_acquisition = threading.Event()
        self.acquisition = asyncio.create_task(self._run_acquisition(count_time))
        return self.acquisition

    async def _run_acquisition(self, count_time):
        try:
            await self.acquire(self.stop_acquisition, count_time)
        finally:
            if self.loaded_format[1] == 'legacy':
                await self._finish_series()
            self.acquisition = None

    async def _finish_series(self):
        if self.v2_series is not None:
            self.v2_series.end()
            self.v2_series = None
        else:
            await self.send_end_of_series(self.series)
        self.armed = False
        self.stream['status']['state']['value'] = 'ready'

    async def status_update(self):
        raise NotImplementedError

    @property
    def stream_enabled(self):
        return self.stream['config']['mode']['value'] == 'enabled'

    async def send_global_header_data(self, series):
        if not self.stream_enabled:
            return
        detail = self.stream['config']['header_detail']['value']
        header = dict(htype='dheader-1.0', series=series, header_detail=detail)
        parts = [
            json.dumps(header).encode()
        ]
        if detail in ('basic', 'all'):
            config_header = {k: v['value'] for k, v in self.config.items()
                             if k not in ('pixel_mask', 'flatfield')}
            parts.append(json.dumps(config_header).encode())
        if detail == 'all':
            arrays = (
                ('dflatfield-1.0', numpy.ones(self.shape, dtype='<f4')),
                ('dpixelmask-1.0', numpy.zeros(self.shape, dtype='<u4')),
                ('dcountrate_table-1.0', numpy.zeros((1000, 2), dtype='<f4')),
            )
            for htype, array in arrays:
                header = dict(htype=htype, shape=array.shape[::-1], type=array.dtype.name)
                parts.extend((json.dumps(header).encode(), zmq.Frame(array)))
            appendix = self.stream['config']['header_appendix']['value']
            if appendix:
                parts.append(appendix.encode())
        self.zmq.send(*parts)

    async def send_end_of_series(self, series):
        if not self.stream_enabled:
            return
        header = dict(htype='dseries_end-1.0', series=series)
        self.zmq.send(json.dumps(header).encode())

    async def monitor_clear(self):
        raise NotImplementedError

    async def monitor_initialize(self):
        raise NotImplementedError

    async def filewriter_clear(self):
        raise NotImplementedError

    async def filewriter_initialize(self):
        raise NotImplementedError

    async def stream_initialize(self):
        pass

    async def system_restart(self):
        raise NotImplementedError


_this_dir = pathlib.Path(__file__).parent
static_dir = _this_dir / "static"


app = FastAPI()
app.mount("/static", StaticFiles(directory=static_dir, packages=["bootstrap4"]), name="static")
templates = Jinja2Templates(_this_dir / 'templates')


@app.get('/')
def index(request: Request):
    return templates.TemplateResponse(request=request, name='index.html')


# DETECTOR MODULE =============================================================

@app.get('/detector/api/version/')
def version():
    return dict(value=app.detector.version, value_type='string')


# CONFIG task -----------------------------------------------------------------

@app.get('/detector/api/{version}/config/keys')
def detector_config_keys(version: Version):
    return list(app.detector.config)


@app.get('/detector/api/{version}/config/{param:path}')
def detector_config(version: Version, param: str):
    return get_config(app.detector.config, param)


@app.put('/detector/api/{version}/config/{param:path}')
async def detector_config_put(version: Version, param: str, body: dict = Body(...)) -> List[str]:
    if app.detector.armed and (app.detector.v2_series is not None or param == 'compression'):
        raise HTTPException(409, 'Disarm before changing detector configuration')
    set_config(app.detector.config, param, body)
    return ["bit_depth_image", "count_time",
            "countrate_correction_count_cutoff",
            "frame_count_time", "frame_period", "nframes_sum"]


# STATUS task -----------------------------------------------------------------

@app.get('/detector/api/{version}/status/{param:path}')
def detector_status(version: Version, param: str):
    return get_config(app.detector.status, param)


# COMMAND task ----------------------------------------------------------------

@app.put('/detector/api/{version}/command/initialize')
async def initialize(version: Version):
    return await app.detector.initialize()


@app.put('/detector/api/{version}/command/arm')
async def arm(version: Version):
    return {'sequence id': await app.detector.arm()}


@app.put('/detector/api/{version}/command/disarm')
async def disarm(version: Version):
    return {'sequence id': await app.detector.disarm()}


@app.put('/detector/api/{version}/command/trigger')
async def trigger(version: Version, count_time: float = None):
    await asyncio.shield(app.detector.trigger(count_time))


@app.put('/detector/api/{version}/command/cancel')
async def cancel(version: Version):
    return {'sequence id': await app.detector.cancel()}


@app.put('/detector/api/{version}/command/abort')
async def abort(version: Version):
    return {'sequence id': await app.detector.abort()}


@app.put('/detector/api/{version}/command/status_update')
async def status_update(version: Version):
    return await app.detector.status_update()


# MONITOR MODULE ==============================================================

@app.get('/monitor/api/{version}/config/{param}')
def monitor_config(version: Version, param: str):
    return app.detector.monitor['config'][param]


@app.put('/monitor/api/{version}/config/{param}')
def monitor_config_put(version: Version, param: str, body=Body(...)):
    app.detector.monitor['config'][param]['value'] = body['value']


@app.get('/monitor/api/{version}/images')
def images(version: Version, param: str):
    raise NotImplementedError


@app.get('/monitor/api/{version}/images/{series}/{image}')
def image(version: Version, series: int, image: int):
    # Return image in TIFF format
    raise NotImplementedError


@app.get('/monitor/api/{version}/images/monitor')
def last_image(version: Version):
    # Return last image in TIFF format
    raise NotImplementedError


@app.get('/monitor/api/{version}/images/next')
def consume_image(version: Version):
    # Consume first image in TIFF format
    raise NotImplementedError


@app.get('/monitor/api/{version}/status/{param}')
def consume_image(version: Version, param: str):
    return app.detector.monitor['status'][param]


@app.put('/monitor/api/{version}/command/clear')
async def monitor_clear(version: Version):
    await app.detector.monitor_clear()


@app.put('/monitor/api/{version}/command/initialize')
async def monitor_initialize(version: Version):
    await app.detector.monitor_initialize()


# FILE WRITER MODULE ==========================================================

@app.get('/filewriter/api/{version}/config/{param}')
def filewriter_config(version: Version, param: str):
    return app.detector.filewriter['config'][param]


@app.put('/filewriter/api/{version}/config/{param}')
def filewriter_config_put(version: Version, param: str, body=Body(...)):
    app.detector.filewriter['config'][param]['value'] = body['value']


@app.get('/filewriter/api/{version}/status/{param}')
def filewriter_config(version: Version, param: str):
    return app.detector.filewriter['status'][param]


@app.get('/filewriter/api/{version}/files')
def file_list(version: Version):
    raise NotImplementedError


@app.put('/filewriter/api/{version}/command/clear')
async def filewriter_clear(version: Version):
    return await app.detector.filewriter_clear()


@app.put('/filewriter/api/{version}/command/initialize')
async def filewriter_initialize(version: Version):
    return await app.detector.filewriter_initialize()


# DATA MODULE =================================================================

@app.get('/data/{pattern}_master.h5')
def master_file(version: Version, pattern: str):
    raise NotImplementedError


@app.get('/data/{pattern}_data_{file_nb}.h5')
def data_file(version: Version, pattern: str, file_nb: int):
    raise NotImplementedError



# STREAM MODULE ===============================================================

@app.get('/stream/api/{version}/status/{param}')
def stream_status(version: Version, param: str):
    return app.detector.stream['status'][param]


@app.get('/stream/api/{version}/config/{param}')
def stream_config(version: Version, param: str):
    return get_config(app.detector.stream['config'], param)


@app.put('/stream/api/{version}/config/{param}')
async def stream_config_put(version: Version, param: str, body: dict = Body(...)):
    return update_stream_config({param: body})


@app.put('/stream/api/{version}/config')
async def stream_config_bulk_put(version: Version, body: dict = Body(...)):
    return update_stream_config(body)


def update_stream_config(updates):
    if app.detector.armed:
        raise HTTPException(409, 'Disarm before changing stream configuration')
    settings = app.detector.stream['config']
    changes = {param: config_value(settings, param, body) for param, body in updates.items()}
    for param, value in changes.items():
        settings[param]['value'] = value


def get_config(settings, param):
    try:
        return settings[param]
    except KeyError:
        raise HTTPException(404, f'Unknown parameter {param}') from None


def set_config(settings, param, body):
    value = config_value(settings, param, body)
    settings[param]['value'] = value


def config_value(settings, param, body):
    entry = get_config(settings, param)
    if entry['access_mode'] == 'r':
        raise HTTPException(403, f'{param} is read-only')
    if not isinstance(body, dict) or 'value' not in body:
        raise HTTPException(400, 'Expected a value')
    value = body['value']
    allowed = entry.get('allowed_values')
    if allowed is not None and value not in allowed:
        raise HTTPException(400, f'{param} must be one of {allowed}')
    return value


@app.put('/stream/api/{version}/command/initialize')
async def stream_initialize(version: Version):
    await app.detector.stream_initialize()


# SYSTEM MODULE ===============================================================

@app.get('/system/api/{version}/status/{param}')
def system_status(version: Version, param: str):
    return app.detector.system['status'][param]


@app.put('/system/api/{version}/command/restart')
async def system_restart(version: Version):
    return await app.detector.system_restart()
