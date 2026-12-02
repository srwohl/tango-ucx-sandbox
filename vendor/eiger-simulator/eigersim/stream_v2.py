"""Encode DECTRIS Stream V2 series and image messages."""

from uuid import uuid4

import cbor2
import numpy

from .dataset import compress
from .tool import utc_str


PIXEL_TAG = {8: 64, 16: 69, 32: 70}
TICKS_PER_SECOND = 1_000_000_000
SELF_DESCRIBED_CBOR = 55799


def _typed_array(tag, payload, compression, element_size):
    modifier = element_size if compression == 'bslz4' else 0
    return cbor2.CBORTag(tag, cbor2.CBORTag(56500, [compression, modifier, payload]))


def _image_array(tag, shape, payload, compression, element_size):
    return cbor2.CBORTag(40, [shape, _typed_array(tag, payload, compression, element_size)])


def image_data(payloads, shape, bits, compression):
    return {channel: _image_array(PIXEL_TAG[bits], shape, payload, compression, bits // 8)
            for channel, payload in payloads.items()}


class Series:
    def __init__(self, socket, series_id, cfg, stream_cfg, shape, channels):
        self.socket = socket
        self.ids = {'series_id': series_id, 'series_unique_id': str(uuid4())}
        arm_date = cbor2.CBORTag(0, cfg['data_collection_date'] + 'Z')
        self.series_date = None
        self.image_appendix = stream_cfg['image_appendix']
        self.start_message = {
            'type': 'start',
            **self.ids,
            'arm_date': arm_date,
            'beam_center_x': float(cfg['beam_center_x']),
            'beam_center_y': float(cfg['beam_center_y']),
            'channels': list(channels),
            'count_time': float(cfg['count_time']),
            'frame_time': float(max(cfg['frame_time'], cfg['count_time'])),
            'countrate_correction_enabled': cfg['countrate_correction_applied'],
            'detector_description': cfg['description'],
            'detector_serial_number': cfg['detector_number'],
            'detector_translation': [0., 0., float(cfg['detector_distance'])],
            'flatfield_enabled': cfg['flatfield_correction_applied'],
            'goniometer': {axis: {'start': float(cfg[f'{axis}_start']),
                                  'increment': float(cfg[f'{axis}_increment'])}
                           for axis in ('chi', 'kappa', 'omega', 'phi', 'two_theta')},
            'image_dtype': f"uint{cfg['bit_depth_image']}",
            'image_size_x': shape[1],
            'image_size_y': shape[0],
            'incident_energy': float(cfg['photon_energy']),
            'incident_wavelength': float(cfg['wavelength']),
            'number_of_images': cfg['nimages'],
            'pixel_mask_enabled': cfg['pixel_mask_applied'],
            'pixel_size_x': float(cfg['x_pixel_size']),
            'pixel_size_y': float(cfg['y_pixel_size']),
            'saturation_value': (1 << cfg['bit_depth_image']) - 2,
            'sensor_material': cfg['sensor_material'],
            'sensor_thickness': float(cfg['sensor_thickness']),
            'threshold_energy': {channel: float(cfg[f'threshold/{channel[-1]}/energy'])
                                 for channel in channels if channel != 'difference'},
            'virtual_pixel_interpolation_enabled': False,
        }
        if stream_cfg['header_appendix'] != '':
            self.start_message['user_data'] = stream_cfg['header_appendix']
        if stream_cfg['header_detail'] == 'all':
            self.start_message.update(self._calibration(shape, channels))

    @staticmethod
    def _calibration(shape, channels):
        flatfield = numpy.ones(shape, dtype='<f4')
        mask = numpy.zeros(shape, dtype='<u4')
        count_table = numpy.arange(2000, dtype='<u4')
        flatfield_data = _image_array(85, shape, compress(flatfield, 'bslz4', 'cbor'), 'bslz4', 4)
        mask_data = _image_array(70, shape, compress(mask, 'bslz4', 'cbor'), 'bslz4', 4)
        count_data = _typed_array(70, compress(count_table.reshape(1, -1), 'bslz4', 'cbor'), 'bslz4', 4)
        return {
            'flatfield': {channel: flatfield_data for channel in channels if channel != 'difference'},
            'pixel_mask': dict.fromkeys(channels, mask_data),
            'countrate_correction_lookup_table': count_data,
        }

    def start(self):
        self._send(self.start_message)
        self.start_message = None

    def begin(self):
        self.series_date = cbor2.CBORTag(0, utc_str() + 'Z')

    def image(self, data, index, start_ns, stop_ns):
        message = {
            'type': 'image',
            **self.ids,
            'image_id': index,
            'series_date': self.series_date,
            'start_time': [start_ns, TICKS_PER_SECOND],
            'stop_time': [stop_ns, TICKS_PER_SECOND],
            'real_time': [stop_ns - start_ns, TICKS_PER_SECOND],
            'data': data,
        }
        if self.image_appendix != '':
            message['user_data'] = self.image_appendix
        self._send(message)

    def end(self):
        self._send({'type': 'end', **self.ids})

    def _send(self, message):
        self.socket.send(cbor2.dumps(cbor2.CBORTag(SELF_DESCRIBED_CBOR, message)))
