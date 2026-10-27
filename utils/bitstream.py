"""Versioned MRT container: dimensions, rANS payload, fixed-width LFQ indices.

Uniform coding of a 2**hyper_dim LFQ alphabet needs exactly hyper_dim bits/index.
The container includes all information needed to decode with the same model.
"""
import struct
import numpy as np

HEADER = struct.Struct('>4sBIIHHBBQQ')
MAGIC = b'MRT1'


def pack_indices(indices, bits):
    values = np.asarray(indices, dtype=np.int64).reshape(-1)
    if not 1 <= bits <= 16 or np.any(values < 0) or np.any(values >= 2**bits):
        raise ValueError('Invalid LFQ indices or bit width')
    binary = ((values[:, None] >> np.arange(bits)) & 1).astype(np.uint8)
    return np.packbits(binary.reshape(-1), bitorder='little').tobytes()


def unpack_indices(payload, count, bits):
    if not 1 <= bits <= 16 or len(payload) != (count * bits + 7) // 8:
        raise ValueError('Invalid LFQ payload size')
    binary = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder='little')[:count * bits]
    return (binary.reshape(count, bits).astype(np.int64) << np.arange(bits)).sum(axis=1)


def encode_container(height, width, window, tokens, bits, main, indices):
    hyper = pack_indices(indices, bits)
    header = HEADER.pack(MAGIC, 1, height, width, window, tokens, bits, 0, len(main), len(hyper))
    return header + main + hyper


def decode_container(data):
    if len(data) < HEADER.size:
        raise ValueError('Truncated MRT header')
    magic, version, h, w, window, tokens, bits, flags, ny, nz = HEADER.unpack_from(data)
    if magic != MAGIC or version != 1 or flags != 0:
        raise ValueError('Unsupported MRT bitstream')
    if min(h, w, window, tokens) <= 0 or ny == 0 or len(data) != HEADER.size + ny + nz:
        raise ValueError('Invalid MRT dimensions or payload lengths')
    count = ((h + window - 1) // window) * ((w + window - 1) // window) * tokens
    indices = unpack_indices(data[HEADER.size + ny:], count, bits)
    return {'height': h, 'width': w, 'window': window, 'tokens': tokens, 'bits': bits,
            'main': data[HEADER.size:HEADER.size + ny], 'indices': indices,
            'main_bytes': ny, 'hyper_bytes': nz, 'header_bytes': HEADER.size}
