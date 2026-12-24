from __future__ import annotations

import struct
import numpy as np

from moe_research.numerics import (
    dequantize_weight,
    quantized_linear,
    rms_norm,
    sigmoid,
    silu,
    softmax,
    squared_relu,
)
from moe_research.quant_k import dequantize_q4_k, dequantize_q6_k
from moe_research.quant_mxfp4 import dequantize_mxfp4


def test_supported_dequant_dispatch_roundtrip_and_error():
    x = np.array([1.0, -2.0], dtype=np.float32)
    np.testing.assert_array_equal(dequantize_weight(x.tobytes(), 0), x)
    f16 = np.array([1.0, -0.5], dtype=np.float16)
    np.testing.assert_array_equal(dequantize_weight(f16.tobytes(), 1), f16.astype(np.float32))
    assert dequantize_weight(bytes(17), 39).shape == (32,)
    assert dequantize_weight(bytes(144), 12).shape == (256,)
    assert dequantize_weight(bytes(210), 14).shape == (256,)
    try:
        dequantize_weight(b"", 99)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown type must fail")


def test_quantized_linear_matches_dequantized_matmul_for_f32_mxfp4_and_chunks():
    rng = np.random.default_rng(4)
    # F32: dims [in, out]
    x = rng.standard_normal((2, 4)).astype(np.float32)
    w = rng.standard_normal((3, 4)).astype(np.float32)
    got = quantized_linear(x, w.tobytes(), (4, 3), 0)
    np.testing.assert_allclose(got, x @ w.T, rtol=1e-6, atol=1e-6)

    # MXFP4: 2 output rows x 32 input cols => 2 blocks.
    block0 = bytes([128]) + bytes([0x21]) * 16  # low=1, high=2 => d=1
    block1 = bytes([127]) + bytes([0x10]) * 16  # low=0, high=1 => d=.5
    wq = dequantize_mxfp4(block0 + block1).reshape(2, 32)
    xq = rng.standard_normal((1, 32)).astype(np.float32)
    got = quantized_linear(xq, block0 + block1, (32, 2), 39, row_chunk=1)
    np.testing.assert_allclose(got, xq @ wq.T, rtol=1e-5, atol=1e-5)

    # Invalid width/bytes are rejected instead of silently truncating.
    try:
        quantized_linear(xq, block0, (32, 2), 39)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong byte count must fail")


def test_rms_norm_ops_and_softmax():
    x = np.array([[3.0, 4.0]], dtype=np.float32)
    y = rms_norm(x, None, eps=0.0)
    np.testing.assert_allclose(y, np.array([[3.0, 4.0]], dtype=np.float32) / np.sqrt(12.5), rtol=1e-5)
    np.testing.assert_allclose(np.sum(softmax(x), axis=-1), [1.0], rtol=1e-6)
    np.testing.assert_allclose(sigmoid(np.array([0.0, 100.0, -100.0], dtype=np.float32)), [0.5, 1.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(squared_relu(np.array([-1.0, 2.0, 20.0], dtype=np.float32)), [0.0, 4.0, 256.0])
    np.testing.assert_allclose(silu(np.array([1.0], dtype=np.float32)), [1.0 / (1.0 + np.exp(-1.0))], rtol=1e-6)
