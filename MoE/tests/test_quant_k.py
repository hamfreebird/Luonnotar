from __future__ import annotations

import struct
import numpy as np

from moe_research.quant_k import (
    Q4_K_BYTES,
    Q6_K_BYTES,
    dequantize_q4_k,
    dequantize_q6_k,
)


def test_q4_k_block_formula_with_packed_scale_min():
    # d=1, dmin=0.5, all eight subblocks sc=2, m=3 -> low nibble=1, high=2.
    scales = bytes([2, 2, 2, 2, 3, 3, 3, 3]) + bytes([0x32]) * 4
    block = struct.pack("<ee", 1.0, 0.5) + scales + bytes([0x21]) * 128
    assert len(block) == Q4_K_BYTES
    got = dequantize_q4_k(block)
    expected = np.empty(256, dtype=np.float32)
    for g in range(4):
        expected[g * 64 : g * 64 + 32] = 0.5
        expected[g * 64 + 32 : g * 64 + 64] = 2.5
    np.testing.assert_array_equal(got, expected)


def test_q4_k_empty_and_bad_length():
    assert dequantize_q4_k(b"").shape == (0,)
    try:
        dequantize_q4_k(b"\0" * (Q4_K_BYTES - 1))
    except ValueError:
        pass
    else:
        raise AssertionError("bad Q4_K length must fail")


def test_q6_k_block_formula():
    # d=0.5; ql/qh all zero -> every q becomes 0-32 = -32.
    # Signed scales 1..16 -> distinct per-16-element group and per 32-column.
    scales = bytes(range(1, 17))
    block = bytes([0]) * 192 + scales + struct.pack("<e", 0.5)
    assert len(block) == Q6_K_BYTES
    got = dequantize_q6_k(block).reshape(2, 4, 2, 16)  # 128-nibble half, q1..q4, scale group, 16 rows
    sc = np.arange(1, 17, dtype=np.float32)
    for n in range(2):
        for qidx in range(4):
            for is_ in range(2):
                expected = 0.5 * sc[n * 8 + (is_ + 2 * qidx)] * (-32.0)
                np.testing.assert_array_equal(got[n, qidx, is_], np.full(16, expected, dtype=np.float32))


def test_q6_k_empty_and_bad_length():
    assert dequantize_q6_k(b"").shape == (0,)
    try:
        dequantize_q6_k(b"\0" * (Q6_K_BYTES - 1))
    except ValueError:
        pass
    else:
        raise AssertionError("bad Q6_K length must fail")
