"""Small float32 reference operators for the future CPU correctness baseline.

These are intentionally simple and memory-bounded: they provide a reference
for optimized kernels, not a fast inference path.
"""

from __future__ import annotations

import numpy as np

from .quant_k import dequantize_q4_k, dequantize_q6_k
from .quant_mxfp4 import dequantize_mxfp4


def dequantize_weight(data: bytes | bytearray | memoryview | np.ndarray, type_id: int) -> np.ndarray:
    """Decode supported GGML weight types to float32."""
    if type_id == 0:  # F32
        return np.frombuffer(data, dtype="<f4").astype(np.float32, copy=False)
    if type_id == 1:  # F16
        return np.frombuffer(data, dtype="<f2").astype(np.float32)
    if type_id == 12:
        return dequantize_q4_k(data)
    if type_id == 14:
        return dequantize_q6_k(data)
    if type_id == 39:
        return dequantize_mxfp4(data)
    raise ValueError(f"unsupported GGML weight type {type_id}")


def _block_geometry(type_id: int) -> tuple[int, int]:
    if type_id == 0:
        return 1, 4
    if type_id == 1:
        return 1, 2
    if type_id == 12:
        return 256, 144
    if type_id == 14:
        return 256, 210
    if type_id == 39:
        return 32, 17
    raise ValueError(f"unsupported GGML weight type {type_id}")


def quantized_linear(
    x: np.ndarray,
    weight_bytes: bytes | bytearray | memoryview | np.ndarray,
    dims: tuple[int, ...],
    type_id: int,
    *,
    row_chunk: int = 0,
) -> np.ndarray:
    """Reference ``y = x @ W.T`` for a GGML row-major (ne0 contiguous) tensor.

    ``dims[0]`` is the input width; the product of the remaining dims is the
    number of output rows. ``row_chunk`` bounds temporary decoded weights for
    large matrices (0 means all rows at once).
    """
    if len(dims) < 2:
        raise ValueError("linear tensor needs at least two dims")
    n_in = int(dims[0])
    n_out = 1
    for d in dims[1:]:
        n_out *= int(d)
    if x.shape[-1] != n_in:
        raise ValueError(f"x has last dim {x.shape[-1]}, weight expects {n_in}")
    qblock, qbytes = _block_geometry(type_id)
    if n_in % qblock:
        raise ValueError(f"input width {n_in} not divisible by block {qblock}")
    blocks_per_row = n_in // qblock
    row_bytes = blocks_per_row * qbytes
    raw = (
        np.ascontiguousarray(weight_bytes).view(np.uint8).reshape(-1)
        if isinstance(weight_bytes, np.ndarray)
        else np.frombuffer(weight_bytes, dtype=np.uint8)
    )
    if raw.size != n_out * row_bytes:
        raise ValueError(
            f"weight bytes {raw.size} != n_out {n_out} * row_bytes {row_bytes}"
        )
    x32 = np.asarray(x, dtype=np.float32)
    x_2d = x32.reshape(-1, n_in)
    out = np.empty((x_2d.shape[0], n_out), dtype=np.float32)
    chunk = n_out if row_chunk <= 0 else min(int(row_chunk), n_out)
    for start in range(0, n_out, chunk):
        end = min(n_out, start + chunk)
        w = dequantize_weight(raw[start * row_bytes : end * row_bytes], type_id)
        w = w.reshape(end - start, n_in)
        out[:, start:end] = x_2d @ w.T
    return out.reshape(x32.shape[:-1] + (n_out,))


def rms_norm(x: np.ndarray, weight: np.ndarray | None = None, eps: float = 1e-5) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    denom = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    y = x32 / denom
    return y if weight is None else y * np.asarray(weight, dtype=np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x32)
    pos = x32 >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x32[pos]))
    e = np.exp(x32[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return (x32 * sigmoid(x32)).astype(np.float32)


def squared_relu(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    clipped = np.clip(x32, 0.0, 16.0)  # NemoChonk relu_clamp=16 (public impl)
    return clipped * clipped


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    m = np.max(x32, axis=axis, keepdims=True)
    e = np.exp(x32 - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)
