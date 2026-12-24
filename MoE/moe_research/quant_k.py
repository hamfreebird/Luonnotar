"""Reference scalar-format decoders for GGML Q4_K and Q6_K weights.

These implement the exact block layouts used by llama.cpp/ggml:

* Q4_K: 256 values / 144 bytes (FP16 d, FP16 dmin, 12 packed scale/min bytes,
  128 bytes of nibbles);
* Q6_K: 256 values / 210 bytes (128 low-bit bytes, 64 high-bit bytes,
  16 signed scales, FP16 d).

They are correctness references for the CPU baseline, not optimized kernels.
"""

from __future__ import annotations

import numpy as np


QK_K = 256
Q4_K_BYTES = 144
Q6_K_BYTES = 210


def _f16_columns(blocks_u8: np.ndarray, start: int) -> np.ndarray:
    col = np.ascontiguousarray(blocks_u8[:, start : start + 2])
    return col.view("<f2").reshape(-1).astype(np.float32)


def _scale_min_k4(scales: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ``get_scale_min_k4`` for sub-block j (0..7)."""
    if j < 4:
        return scales[:, j] & 63, scales[:, j + 4] & 63
    return (
        (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4),
        (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4),
    )


def dequantize_q4_k(data: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Decode Q4_K blocks into a flat float32 array."""
    raw = (
        np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        if isinstance(data, np.ndarray)
        else np.frombuffer(data, dtype=np.uint8)
    )
    if raw.size % Q4_K_BYTES:
        raise ValueError(f"Q4_K length {raw.size} is not divisible by {Q4_K_BYTES}")
    b = raw.reshape(-1, Q4_K_BYTES)
    if b.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    d = _f16_columns(b, 0)
    dmin = _f16_columns(b, 2)
    scales = b[:, 4:16]
    qs = b[:, 16:144]
    out = np.empty((b.shape[0], QK_K), dtype=np.float32)
    for g in range(4):
        sc0, m0 = _scale_min_k4(scales, 2 * g)
        sc1, m1 = _scale_min_k4(scales, 2 * g + 1)
        q = qs[:, g * 32 : (g + 1) * 32].astype(np.uint8)
        out[:, g * 64 : g * 64 + 32] = (
            d[:, None] * sc0[:, None].astype(np.float32)
        ) * (q & 0x0F).astype(np.float32) - dmin[:, None] * m0[:, None].astype(np.float32)
        out[:, g * 64 + 32 : g * 64 + 64] = (
            d[:, None] * sc1[:, None].astype(np.float32)
        ) * (q >> 4).astype(np.float32) - dmin[:, None] * m1[:, None].astype(np.float32)
    return out.reshape(-1)


def dequantize_q6_k(data: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Decode Q6_K blocks into a flat float32 array."""
    raw = (
        np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        if isinstance(data, np.ndarray)
        else np.frombuffer(data, dtype=np.uint8)
    )
    if raw.size % Q6_K_BYTES:
        raise ValueError(f"Q6_K length {raw.size} is not divisible by {Q6_K_BYTES}")
    b = raw.reshape(-1, Q6_K_BYTES)
    if b.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    d = _f16_columns(b, 208)
    ql_all = b[:, 0:128]
    qh_all = b[:, 128:192]
    sc_all = b[:, 192:208].view(np.int8).astype(np.int16)
    out = np.empty((b.shape[0], QK_K), dtype=np.float32)
    l = np.arange(32)
    for n in range(2):
        ql = ql_all[:, n * 64 : (n + 1) * 64]
        qh = qh_all[:, n * 32 : (n + 1) * 32]
        sc = sc_all[:, n * 8 : (n + 1) * 8]
        q1 = ((ql[:, l] & 0x0F) | (((qh[:, l] >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql[:, l + 32] & 0x0F) | (((qh[:, l] >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql[:, l] >> 4) | (((qh[:, l] >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql[:, l + 32] >> 4) | (((qh[:, l] >> 6) & 3) << 4)).astype(np.int16) - 32
        is_ = (l // 16).astype(np.intp)
        base = n * 128
        out[:, base : base + 32] = d[:, None] * sc[:, is_].astype(np.float32) * q1.astype(np.float32)
        out[:, base + 32 : base + 64] = d[:, None] * sc[:, is_ + 2].astype(np.float32) * q2.astype(np.float32)
        out[:, base + 64 : base + 96] = d[:, None] * sc[:, is_ + 4].astype(np.float32) * q3.astype(np.float32)
        out[:, base + 96 : base + 128] = d[:, None] * sc[:, is_ + 6].astype(np.float32) * q4.astype(np.float32)
    return out.reshape(-1)
