from __future__ import annotations

import numpy as np

from moe_research.quant_mxfp4 import (
    BLOCK_BYTES,
    KVALUES_MXFP4,
    dequantize_mxfp4,
    e8m0_half_to_float,
)


def test_mxfp4_scale_helper_matches_declared_powers():
    got = e8m0_half_to_float(np.array([0, 1, 2, 127, 128, 129], dtype=np.uint8))
    np.testing.assert_array_equal(got, np.array([2.0**-128, 2.0**-127, 2.0**-126, 0.5, 1.0, 2.0], dtype=np.float32))


def test_mxfp4_decode_nibble_order_and_scale():
    # 16 bytes: low nibble = 0, high nibble = 1..8/9.. etc.
    # Make each packed byte 0x10 (low=0, high=1); expected low half all 0,
    # high half all 1*scale.
    block = bytes([128]) + bytes([0x10]) * 16
    got = dequantize_mxfp4(block)
    assert got.shape == (32,) and got.dtype == np.float32
    np.testing.assert_array_equal(got[:16], np.zeros(16, dtype=np.float32))
    np.testing.assert_array_equal(got[16:], np.ones(16, dtype=np.float32))


def test_mxfp4_all_code_values_and_negative_scale_codes():
    # Pack indices 0..15 as low nibbles and their negative counterparts as
    # high nibbles. Scale 127 => 0.5.
    codes = np.arange(16, dtype=np.uint8)
    packed = (codes | ((codes + 8) % 16) << 4).astype(np.uint8)
    block = bytes([127]) + packed.tobytes()
    got = dequantize_mxfp4(block)
    np.testing.assert_array_equal(got[:16], KVALUES_MXFP4.astype(np.float32) * 0.5)
    np.testing.assert_array_equal(got[16:], KVALUES_MXFP4[(codes + 8) % 16].astype(np.float32) * 0.5)


def test_mxfp4_multiple_blocks_and_invalid_length():
    data = (bytes([128]) + bytes([0x10]) * 16) * 2
    assert dequantize_mxfp4(data).shape == (64,)
    for bad in (b"", b"\x00", b"\x00" * (BLOCK_BYTES - 1)):
        if len(bad) % BLOCK_BYTES:
            try:
                dequantize_mxfp4(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("non-whole block input must fail")
