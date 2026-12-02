"""Build a bounded replay set from generated images or a DECTRIS HDF5 master."""

import pathlib
import pickle
import struct

import bitshuffle
import bitshuffle.h5  # Registers the DECTRIS HDF5 filter.
import h5py
import lz4.block
import numpy


BITSHUFFLE_BLOCK_BYTES = 8192
LZ4_BLOCK_BYTES = 1 << 20
SYNTHETIC_FRAME_COUNT = 4
UINT16 = numpy.dtype('<u2')


def _bitshuffle_header(shape, dtype):
    height, width = shape
    return struct.pack('>QI', height * width * dtype.itemsize, BITSHUFFLE_BLOCK_BYTES)


def _lz4_hdf5(raw):
    blocks = [struct.pack('>QI', len(raw), LZ4_BLOCK_BYTES)]
    for offset in range(0, len(raw), LZ4_BLOCK_BYTES):
        block = raw[offset:offset + LZ4_BLOCK_BYTES]
        compressed = lz4.block.compress(block, store_size=False)
        payload = compressed if len(compressed) < len(block) else block
        blocks.extend((struct.pack('>I', len(payload)), payload))
    return b''.join(blocks)


def compress(frame, compression, stream_format):
    if compression == 'lz4':
        if stream_format == 'cbor':
            return _lz4_hdf5(memoryview(frame).cast('B'))
        return lz4.block.compress(frame, store_size=False)
    block_elements = BITSHUFFLE_BLOCK_BYTES // frame.dtype.itemsize
    payload = bitshuffle.compress_lz4(frame, block_size=block_elements)
    return _bitshuffle_header(frame.shape, frame.dtype) + payload.tobytes()


def _hdf5_frames(path, shape, bit_depths):
    with h5py.File(path, 'r') as master:
        data = master.get('/entry/data')
        if not isinstance(data, h5py.Group):
            raise ValueError(f'{path}: expected an /entry/data group')
        datasets = []
        dtype = None
        for name in sorted(data):
            entry = data.get(name)
            if entry is None:
                raise ValueError(f'{path}: cannot open HDF5 link /entry/data/{name}')
            if not isinstance(entry, h5py.Dataset):
                continue
            if entry.ndim != 3 or entry.shape[1:] != shape:
                if name == 'data' or name.startswith('data_'):
                    raise ValueError(
                        f'{path}: /entry/data/{name} has shape {entry.shape}, '
                        f'expected (frames, {shape[0]}, {shape[1]})')
                continue
            entry_dtype = entry.dtype.newbyteorder('<')
            if entry_dtype.kind != 'u' or entry_dtype.itemsize * 8 not in bit_depths:
                raise ValueError(f'{path}: unsupported image dtype {entry.dtype}')
            if dtype is not None and entry_dtype != dtype:
                raise ValueError(f'{path}: all image datasets must have the same dtype')
            dtype = entry_dtype
            datasets.append(entry)
        for entry in datasets:
            for index in range(len(entry)):
                yield numpy.asarray(entry[index], dtype=dtype, order='C')


def _synthetic_frames(shape):
    height, width = shape
    rows = 3 * numpy.arange(height, dtype=UINT16)[:, None]
    columns = numpy.arange(width, dtype=UINT16)
    image = rows + columns
    for index in range(SYNTHETIC_FRAME_COUNT):
        yield image + index


def frames_iter(filename, shape, compression, bit_depths, channels, stream_format):
    """Yield (channel payloads, pixel dtype) pairs in replay order."""
    if filename is None:
        source = _synthetic_frames(shape)
    else:
        path = pathlib.Path(filename)
        if path.is_dir():
            # Upstream cache directories store raw compressed data and omit
            # image metadata. The chosen profile supplies the original shape.
            for cache in sorted(path.glob(f'*.{compression}.pickle')):
                with cache.open('rb') as file:
                    for payload in pickle.load(file):
                        if compression == 'bslz4':
                            payload = _bitshuffle_header(shape, UINT16) + payload
                        elif stream_format == 'cbor':
                            raw = lz4.block.decompress(payload, uncompressed_size=shape[0] * shape[1] * 2)
                            payload = _lz4_hdf5(raw)
                        yield {channels[0]: payload}, UINT16
            return
        source = _hdf5_frames(path, shape, bit_depths)

    for frame in source:
        payloads = {channels[0]: compress(frame, compression, stream_format)}
        if 'threshold_2' in channels:
            upper = frame // 2
            payloads['threshold_2'] = compress(upper, compression, stream_format)
            if 'difference' in channels:
                payloads['difference'] = compress(frame - upper, compression, stream_format)
        yield payloads, frame.dtype
