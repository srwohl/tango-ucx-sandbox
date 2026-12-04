"""Decodes bitshuffle-LZ4 (bslz4) on the GPU, from compressed bytes already in GPU memory.

The format, as HDF5's bitshuffle filter and DECTRIS write it: a header of the decoded size (8 bytes) and
the block size in bytes (4 bytes), both big-endian; then each block as a 4-byte big-endian length and its
LZ4 data. A block holds `block` elements, bit-transposed. The last block holds what remains, rounded down
to a multiple of 8 elements, and the last few elements follow uncompressed.

Three kernels: one thread finds the blocks, one warp per block decodes its LZ4, and one thread per
element puts its bits back together.
"""

import math

import cupy

SOURCE = r"""
typedef unsigned char u8;
typedef unsigned long long u64;

__device__ unsigned big_endian(const u8 *p) { return (p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]; }

extern "C" __global__ void find_blocks(const u8 *data, int blocks, u64 *starts, unsigned *lengths, u64 *rest)
{
    u64 at = 12;
    for(int b = 0; b < blocks; ++b)
    {
        lengths[b] = big_endian(data + at);
        starts[b] = at + 4;
        at += 4 + lengths[b];
    }
    *rest = at;
}

// One warp per block. LZ4 is a chain of sequences, each some literal bytes and then a match, a copy of
// earlier output. Every lane reads the same sequence headers, so they agree on each length without
// exchanging anything, and the lanes share each copy. A match may overlap its own output: with offset d,
// byte i of the match is byte i % d of what precedes it, which is already written.
extern "C" __global__ void lz4(const u8 *data, const u64 *starts, const unsigned *lengths, int blocks,
                               u64 block_bytes, u8 *out)
{
    int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if(b >= blocks)
        return; // the whole warp
    const u8 *in = data + starts[b], *end = in + lengths[b];
    u8 *op = out + b * block_bytes;
    while(in < end)
    {
        unsigned token = *in++;
        unsigned literals = token >> 4;
        if(literals == 15)
        {
            unsigned more;
            do { more = *in++; literals += more; } while(more == 255);
        }
        for(unsigned i = lane; i < literals; i += 32)
            op[i] = in[i];
        in += literals;
        op += literals;
        if(in >= end)
            break;
        unsigned offset = in[0] | (in[1] << 8);
        in += 2;
        unsigned length = token & 15;
        if(length == 15)
        {
            unsigned more;
            do { more = *in++; length += more; } while(more == 255);
        }
        length += 4;
        __syncwarp(); // what the other lanes wrote is visible before the match reads it
        const u8 *match = op - offset;
        for(unsigned i = lane; i < length; i += 32)
            op[i] = match[i % offset];
        op += length;
        __syncwarp();
    }
}

// One thread per element of the compressed blocks. In a block of n elements of `size` bytes, bit k of
// byte j of element i is bit i % 8 of byte (j * 8 + k) * n / 8 + i / 8.
extern "C" __global__ void unshuffle(const u8 *shuffled, u64 elements, u64 block, int size, u64 last_block,
                                     u8 *out)
{
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if(e >= elements)
        return;
    u64 b = e / block, i = e % block;
    u64 n = (b + 1) * block <= elements ? block : last_block;
    const u8 *rows = shuffled + b * block * size;
    for(int j = 0; j < size; ++j)
    {
        unsigned value = 0;
        for(int k = 0; k < 8; ++k)
            value |= ((rows[(j * 8 + k) * (n / 8) + i / 8] >> (i % 8)) & 1) << k;
        out[e * size + j] = value;
    }
}
"""

_module = None


def _kernels():
    global _module
    if _module is None:
        _module = cupy.RawModule(code=SOURCE)
    return (_module.get_function(name) for name in ("find_blocks", "lz4", "unshuffle"))


def decode(data, shape, dtype):
    """The image of `shape` and `dtype` in the bslz4 bytes `data`, a CuPy uint8 array."""
    find_blocks, lz4, unshuffle = _kernels()
    size = dtype.itemsize
    header = data[:12].get().tobytes()
    elements = math.prod(shape)
    block = int.from_bytes(header[8:12], "big") // size
    full, remainder = divmod(elements, block)
    last_block = remainder - remainder % 8
    blocks = full + (last_block > 0)
    compressed = full * block + last_block  # the elements in blocks; the rest follow raw
    starts, lengths = cupy.empty(blocks, cupy.uint64), cupy.empty(blocks, cupy.uint32)
    rest = cupy.empty(1, cupy.uint64)
    find_blocks((1,), (1,), (data, cupy.int32(blocks), starts, lengths, rest))
    shuffled = cupy.empty(blocks * block * size, cupy.uint8)
    lz4(((blocks + 3) // 4,), (128,), (data, starts, lengths, cupy.int32(blocks), cupy.uint64(block * size),
                                       shuffled))  # four warps, so four blocks, to a thread block
    out = cupy.empty(elements * size, cupy.uint8)
    unshuffle(((compressed + 255) // 256,), (256,), (shuffled, cupy.uint64(compressed), cupy.uint64(block),
                                                     cupy.int32(size), cupy.uint64(last_block), out))
    if compressed < elements:
        tail = (elements - compressed) * size
        first = int(rest.get()[0])
        out[compressed * size:] = data[first:first + tail]
    return out.view(dtype).reshape(shape)
