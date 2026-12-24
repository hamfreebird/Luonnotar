"""Reference MXFP4 (GGML type 39) decode for the routed experts.

The layout matches ggml's ``block_mxfp4``:
  one E8M0 scale byte + 16 packed bytes -> 32 float values.
Low nibbles decode to positions 0..15; high nibbles to positions 16..31.
The E2M1 lookup stores doubled values (0,1,2,3,4,6,8,12 and negatives), and
the scale helper returns half the E8M0 power-of-two, so their product is the
standard E2M1 * 2^(e-127) value.
This is a correctness reference, not a performance kernel.
"""

from __future__ import annotations

import numpy as np


BLOCK_ELEMENTS = 32
BLOCK_BYTES = 17
KVALUES_MXFP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int16
)


def e8m0_half_to_float(scales: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of GGML_E8M0_TO_FP32_HALF for uint8 scales."""
    e = np.asarray(scales, dtype=np.uint8)
    bits = np.empty(e.shape, dtype=np.uint32)
    ge2 = e >= 2
    bits[~ge2] = np.uint32(0x00200000) << e[~ge2].astype(np.uint32)
    bits[ge2] = (e[ge2].astype(np.uint32) - np.uint32(1)) << np.uint32(23)
    return bits.view(np.float32)


def dequantize_mxfp4(data: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Decode whole MXFP4 blocks into a flat float32 array.

    Raises ValueError when the input is not an integral number of 17-byte
    blocks. The caller is responsible for pass a whole number of rows/blocks.
    """
    if isinstance(data, np.ndarray):
        raw = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
    else:
        raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size % BLOCK_BYTES:
        raise ValueError(
            f"MXFP4 data length {raw.size} is not divisible by {BLOCK_BYTES}"
        )
    blocks = raw.reshape(-1, BLOCK_BYTES)
    scales = e8m0_half_to_float(blocks[:, 0])
    quartets = blocks[:, 1:]
    low = KVALUES_MXFP4[(quartets & 0x0F).astype(np.intp)].astype(np.float32)
    high = KVALUES_MXFP4[(quartets >> 4).astype(np.intp)].astype(np.float32)
    out = np.empty((blocks.shape[0], BLOCK_ELEMENTS), dtype=np.float32)
    out[:, :16] = low * scales[:, None]
    out[:, 16:] = high * scales[:, None]
    return out.reshape(-1)
