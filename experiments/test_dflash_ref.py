"""Synthetic unit tests and optional release-weight checks for dflash_ref.

Run the fast tests with:
    D:\\Dev\\Python\\python.exe -m pytest -q experiments/test_dflash_ref.py

The release-weight tests are opt-in because they audit ~1.4 GB of Q4_K bytes
and run the 2.8B-parameter NumPy forward:
    $env:DFLASH_REF_RUN_REAL='1'
    D:\\Dev\\Python\\python.exe -m pytest -q experiments/test_dflash_ref.py -k real
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dflash_ref as ref


REAL_GGUF = Path(
    os.environ.get(
        "DFLASH_REF_GGUF",
        r"D:\Dev\library-muse-glimmer-1.5-latest\dflash-f60ab6dee108.gguf",
    )
)
RUN_REAL = os.environ.get("DFLASH_REF_RUN_REAL") == "1" and REAL_GGUF.exists()


# ---------------------------------------------------------------------------
# Synthetic block packers (independent inverse layouts used only by tests)
# ---------------------------------------------------------------------------


def pack_q4_k_block(
    d: np.float16,
    dmin: np.float16,
    ds: list[int],
    ms: list[int],
    quants: np.ndarray,
) -> bytes:
    assert len(ds) == len(ms) == 8
    assert all(0 <= x <= 63 for x in ds + ms)
    q = np.asarray(quants, dtype=np.uint8).reshape(256)
    assert q.max() <= 15
    scales = np.zeros(12, dtype=np.uint8)
    for j in range(4):
        scales[j] = (ds[j] & 0x3F) | ((ds[j + 4] & 0x30) << 2)
        scales[j + 4] = (ms[j] & 0x3F) | ((ms[j + 4] & 0x30) << 2)
        scales[8 + j] = (ds[j + 4] & 0x0F) | ((ms[j + 4] & 0x0F) << 4)
    qs = np.zeros(128, dtype=np.uint8)
    for c in range(4):
        qs[c * 32 : (c + 1) * 32] = (
            q[c * 64 : c * 64 + 32] | (q[c * 64 + 32 : c * 64 + 64] << 4)
        )
    return (
        np.float16(d).tobytes()
        + np.float16(dmin).tobytes()
        + scales.tobytes()
        + qs.tobytes()
    )


def scalar_q4_k_reference(block: bytes) -> np.ndarray:
    d = float(np.frombuffer(block[0:2], dtype="<f2")[0])
    dmin = float(np.frombuffer(block[2:4], dtype="<f2")[0])
    s = np.frombuffer(block[4:16], dtype=np.uint8)
    ds = [int(s[j] & 63) for j in range(4)] + [
        int((s[8 + j] & 15) | ((s[j] >> 6) << 4)) for j in range(4)
    ]
    ms = [int(s[j + 4] & 63) for j in range(4)] + [
        int((s[8 + j] >> 4) | ((s[j + 4] >> 6) << 4)) for j in range(4)
    ]
    qs = np.frombuffer(block[16:144], dtype=np.uint8)
    out = np.empty(256, dtype=np.float32)
    for j in range(8):
        chunk = j // 2
        take_high = j % 2
        for i in range(32):
            byte = int(qs[chunk * 32 + i])
            code = (byte >> 4) if take_high else (byte & 15)
            out[j * 32 + i] = np.float32(d * ds[j]) * np.float32(code) - np.float32(
                dmin * ms[j]
            )
    return out


# ---------------------------------------------------------------------------
# Fast synthetic tests
# ---------------------------------------------------------------------------


def test_bf16_widen_and_round_ties_to_even():
    words = np.array([0x3F80, 0xC000, 0x0000, 0x8000, 0x3F00], dtype=np.uint16)
    got = ref.bf16_to_float32(words)
    np.testing.assert_array_equal(got, np.array([1.0, -2.0, 0.0, -0.0, 0.5], dtype=np.float32))

    # 1.0 + half ULP at BF16 precision: high word even -> rounds down.
    down = np.array([0x3F808000], dtype=np.uint32).view(np.float32)
    # Next BF16 has odd low bit -> midpoint rounds up to even.
    up = np.array([0x3F818000], dtype=np.uint32).view(np.float32)
    assert ref.round_to_bf16(down)[0] == np.float32(1.0)
    assert ref.round_to_bf16(up)[0] == ref.bf16_to_float32(np.array([0x3F82], dtype=np.uint16))[0]
    x = np.random.default_rng(3).standard_normal((5, 7), dtype=np.float32)
    rounded = ref.round_to_bf16(x)
    assert np.max(np.abs(rounded - x)) <= np.max(np.abs(x)) * 2.0**-7


def test_q4_k_scales_and_blocks_match_scalar_reference():
    rng = np.random.default_rng(123)
    ds_list = [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 2, 3, 40, 41, 42, 43],
        [63, 32, 16, 8, 63, 0, 31, 15],
    ]
    ms_list = [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [4, 5, 6, 7, 63, 0, 31, 15],
        [1, 2, 3, 4, 5, 6, 7, 8],
    ]
    blocks = []
    for ds, ms in zip(ds_list, ms_list):
        q = rng.integers(0, 16, size=256, dtype=np.uint8)
        blocks.append(pack_q4_k_block(np.float16(0.03125), np.float16(0.015625), ds, ms, q))
    raw = b"".join(blocks)
    got = ref.dequantize_q4_k(np.frombuffer(raw, dtype=np.uint8)).reshape(3, 256)
    for i, block in enumerate(blocks):
        np.testing.assert_allclose(got[i], scalar_q4_k_reference(block), rtol=1e-7, atol=1e-7)

    # The release uses ds[j] == ds[0] and ms[j] == ms[0]: only then may a
    # block be folded into group-256 FP32 affine (scale, bias).
    d = np.float16(0.03125)
    dmin = np.float16(0.015625)
    b = blocks[0]
    qs = np.frombuffer(b[16:144], dtype=np.uint8)
    flat_q = np.empty(256, dtype=np.float32)
    for c in range(4):
        flat_q[c * 64 : c * 64 + 32] = qs[c * 32 : (c + 1) * 32] & 15
        flat_q[c * 64 + 32 : c * 64 + 64] = qs[c * 32 : (c + 1) * 32] >> 4
    folded = flat_q * np.float32(float(d) * ds_list[0][0]) + np.float32(
        -float(dmin) * ms_list[0][0]
    )
    np.testing.assert_allclose(got[0], folded, rtol=0, atol=1e-7)


def test_q4_0_q4_1_q8_0_and_q6_k_decoders_synthetic():
    rng = np.random.default_rng(7)
    f16 = np.array([1.5, -2.25, 0.0625], dtype="<f2")
    np.testing.assert_array_equal(
        ref.dequantize_raw(f16.tobytes(), ref.GGML_TYPE_F16, (3,)),
        f16.astype(np.float32),
    )
    # Q4_0: low nibbles are values 0..15, high nibbles values 16..31.
    q = rng.integers(0, 16, size=32, dtype=np.uint8)
    qs = (q[:16] | (q[16:] << 4)).astype(np.uint8)
    d = np.float16(0.125)
    raw = d.tobytes() + qs.tobytes()
    np.testing.assert_array_equal(
        ref.dequantize_raw(raw, ref.GGML_TYPE_Q4_0, (32,)),
        ((q.astype(np.float32) - 8.0) * np.float32(d)).astype(np.float32),
    )
    # Q4_1
    m = np.float16(-0.25)
    raw = d.tobytes() + m.tobytes() + qs.tobytes()
    np.testing.assert_array_equal(
        ref.dequantize_raw(raw, ref.GGML_TYPE_Q4_1, (32,)),
        (q.astype(np.float32) * np.float32(d) + np.float32(m)).astype(np.float32),
    )
    # Q8_0
    q8 = rng.integers(-128, 128, size=32, dtype=np.int8)
    raw = d.tobytes() + q8.tobytes()
    np.testing.assert_array_equal(
        ref.dequantize_raw(raw, ref.GGML_TYPE_Q8_0, (32,)),
        (q8.astype(np.float32) * np.float32(d)).astype(np.float32),
    )
    # Q6_K: build a block from arbitrary signed 6-bit codes with a direct
    # reference over the documented ql/qh/scales quarters.
    n = 256
    q6 = rng.integers(-32, 32, size=n, dtype=np.int8)
    scales = rng.integers(-10, 11, size=16, dtype=np.int8)
    ql = np.zeros(128, dtype=np.uint8)
    qh = np.zeros(64, dtype=np.uint8)
    for half in range(2):
        for l in range(32):
            vals = [int(q6[half * 128 + l + 32 * k] + 32) for k in range(4)]
            idx = half * 64 + l
            ql[idx] = (vals[0] & 15) | ((vals[2] & 15) << 4)
            ql[idx + 32] = (vals[1] & 15) | ((vals[3] & 15) << 4)
            qh[half * 32 + l] = (
                ((vals[0] >> 4) & 3)
                | (((vals[1] >> 4) & 3) << 2)
                | (((vals[2] >> 4) & 3) << 4)
                | (((vals[3] >> 4) & 3) << 6)
            )
    raw = ql.tobytes() + qh.tobytes() + scales.astype(np.int8).tobytes() + d.tobytes()
    expected = np.empty(n, dtype=np.float32)
    for half in range(2):
        for l in range(32):
            is_ = l // 16
            for k in range(4):
                expected[half * 128 + l + 32 * k] = (
                    np.float32(float(d)) * np.float32(scales[half * 8 + is_ + 2 * k]) *
                    np.float32(q6[half * 128 + l + 32 * k])
                )
    got = ref.dequantize_raw(raw, ref.GGML_TYPE_Q6_K, (n,))
    np.testing.assert_array_equal(got, expected.astype(np.float32))


def _gguf_string(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def test_gguf_reader_skips_large_metadata_and_reads_f32(tmp_path):
    kvs = b""
    kvs += _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("dflash")
    kvs += _gguf_string("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    kvs += _gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
    kvs += _gguf_string("a") + _gguf_string("bb")
    kvs += _gguf_string("dflash.test_flag") + struct.pack("<I", 7) + struct.pack("<?", True)
    kvs += _gguf_string("dflash.target_layers") + struct.pack("<IIQ", 9, 4, 3) + struct.pack("<III", 2, 14, 26)
    infos = _gguf_string("test.f32") + struct.pack("<I", 2) + struct.pack("<QQ", 4, 1) + struct.pack("<IQ", 0, 0)
    prefix = b"GGUF" + struct.pack("<IQQ", 3, 1, 5) + kvs + infos
    prefix += b"\0" * ((-len(prefix)) % 32)
    payload = np.array([[1.0, 2.0, 3.0, 4.0]], dtype="<f4").tobytes()
    path = tmp_path / "tiny.gguf"
    path.write_bytes(prefix + payload)
    r = ref.GGUFReader(path)
    assert r.version == 3
    assert r.metadata["general.architecture"] == "dflash"
    assert r.metadata["dflash.target_layers"] == [2, 14, 26]
    assert r.metadata["dflash.test_flag"] is True
    assert "tokenizer.ggml.tokens" not in r.metadata
    assert r.tensors["test.f32"].dims == (4, 1)
    assert r.tensors["test.f32"].abs_offset == r.data_offset
    np.testing.assert_array_equal(r.load_tensor("test.f32"), np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))


def test_plain_rmsnorm_formula():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, 7), dtype=np.float32)
    w = rng.standard_normal(7, dtype=np.float32)
    eps = 1e-5
    expected = w * x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    np.testing.assert_allclose(ref.plain_rmsnorm(x, w, eps), expected, rtol=2e-6, atol=2e-6)
    normalized = ref.plain_rmsnorm(x, None, eps)
    expected_rms = np.sqrt(
        np.mean(x * x, axis=-1, dtype=np.float32)
        / (np.mean(x * x, axis=-1, dtype=np.float32) + np.float32(eps))
    )
    np.testing.assert_allclose(np.sqrt(np.mean(normalized**2, axis=-1)), expected_rms, rtol=3e-6)


def test_unary_postprocessing_switches():
    raw = np.array([[-1000.0, -1.0, 0.0, 1.0, 1000.0]], dtype=np.float32)
    np.testing.assert_array_equal(ref.postprocess_unary_logits(raw), raw)
    scaled = ref.postprocess_unary_logits(raw, scale=0.2)
    np.testing.assert_allclose(scaled, raw * np.float32(0.2), rtol=0, atol=0)
    final = ref.postprocess_unary_logits(raw, scale=0.1961161345243454, softcap=20.0)
    expected = np.float32(20.0) * np.tanh(
        raw * np.float32(0.1961161345243454) / np.float32(20.0)
    )
    np.testing.assert_allclose(final, expected, rtol=2e-6, atol=1e-5)
    assert float(np.max(np.abs(final))) < 20.0
    assert int(np.argmax(final)) == 4
    with pytest.raises(ValueError):
        ref.postprocess_unary_logits(raw, softcap=0.0)


def test_rope_split_half_pairs_and_norm():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((4, 3, 8), dtype=np.float32)
    pos = np.array([0, 1, 7, 1234], dtype=np.int64)
    y = ref.apply_rope_split_half(x, pos, 500000.0)
    np.testing.assert_allclose(y[0], x[0], rtol=0, atol=0)
    np.testing.assert_allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), rtol=2e-6)
    # Explicit pair rotation for one head at position 7.
    theta = 500000.0
    for i in range(4):
        ang = 7 * theta ** (-2.0 * i / 8)
        c, s = np.float32(np.cos(ang)), np.float32(np.sin(ang))
        np.testing.assert_allclose(y[2, 1, i], x[2, 1, i] * c - x[2, 1, i + 4] * s, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(y[2, 1, i + 4], x[2, 1, i + 4] * c + x[2, 1, i] * s, rtol=2e-6, atol=2e-6)


def test_dynamic_grouped_conv_scalar_reference():
    rng = np.random.default_rng(17)
    w, h, group = 5, 32, 16
    x = rng.standard_normal((w, h), dtype=np.float32)
    base = rng.standard_normal((2, h), dtype=np.float32)
    delta = rng.standard_normal((w, 2, 2, h // group), dtype=np.float32)
    side = 1
    got = ref.dynamic_grouped_conv_side(x, base, delta[:, side], group)
    expected = np.zeros_like(x)
    for i in range(w):
        for g in range(h // group):
            for j in range(group):
                c = g * group + j
                expected[i, c] = (base[0, c] + delta[i, side, 0, g]) * x[i, c]
                if i >= 1:
                    expected[i, c] += (base[1, c] + delta[i, side, 1, g]) * x[i - 1, c]
    np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-6)
    # Position zero has no preceding tap; changing tap-1 has no effect there.
    base0 = base.copy()
    base0[1] += 100.0
    got0 = ref.dynamic_grouped_conv_side(x[:1], base0, delta[:1, side], group)
    exp0 = np.array([(base[0, c] + delta[0, side, 0, c // group]) * x[0, c] for c in range(h)], dtype=np.float32)
    np.testing.assert_allclose(got0[0], exp0, rtol=2e-6, atol=2e-6)


def test_selector_greedy_conditional_walk_and_ties():
    rng = np.random.default_rng(23)
    k, h, rank, vocab, top_k = 3, 6, 4, 8, 3
    hidden = rng.standard_normal((k, h), dtype=np.float32)
    w_hidden = rng.standard_normal((rank, h), dtype=np.float32)
    w_pred = rng.standard_normal((vocab, rank), dtype=np.float32)
    w_succ = rng.standard_normal((vocab, rank), dtype=np.float32)
    unary = rng.standard_normal((k, vocab), dtype=np.float32)
    # Force a top-k tie in row 1: tokens 2,4,6 all equal best unary score.
    unary[1] = -10.0
    unary[1, [2, 4, 6]] = 3.0
    anchor = 5
    details = ref.selector_greedy(
        hidden,
        unary,
        anchor,
        selector_hidden=w_hidden,
        selector_predecessor=w_pred,
        selector_successor=w_succ,
        top_k=top_k,
        bf16_hidden=True,
        return_details=True,
    )
    assert isinstance(details, ref.SelectorGreedyResult)
    g = ref.round_to_bf16(hidden @ w_hidden.T)
    np.testing.assert_array_equal(details.projected_hidden, g)
    tokens = []
    predecessor = anchor
    for i in range(k):
        ids = sorted(range(vocab), key=lambda v: (-float(unary[i, v]), v))[:top_k]
        if i == 1:
            assert ids == [2, 4, 6]
        np.testing.assert_array_equal(details.candidate_ids[i], np.array(ids, dtype=np.int64))
        edges = np.empty(top_k, dtype=np.float32)
        for ci, cand in enumerate(ids):
            acc = np.float32(0.0)
            for r in range(rank):
                acc = np.float32(acc + np.float32(w_pred[predecessor, r] * g[i, r] * w_succ[cand, r]))
            edges[ci] = np.float32(unary[i, cand] + acc)
        np.testing.assert_allclose(details.conditional_edges[i], edges, rtol=2e-5, atol=2e-5)
        chosen = int(np.argmax(edges))
        assert details.selected_indices[i] == chosen
        assert details.predecessor_tokens[i] == predecessor
        pred = ids[chosen]
        tokens.append(pred)
        predecessor = pred
    assert details.tokens == tokens

    # Make all conditional edges equal: lowest-ranked candidate must win.
    w_pred0 = np.zeros((vocab, rank), dtype=np.float32)
    w_succ0 = np.zeros((vocab, rank), dtype=np.float32)
    unary_tie = np.zeros((2, vocab), dtype=np.float32)
    unary_tie[:, 1] = unary_tie[:, 4] = 1.0
    d2 = ref.selector_greedy(
        np.zeros((2, h), dtype=np.float32),
        unary_tie,
        7,
        selector_hidden=w_hidden,
        selector_predecessor=w_pred0,
        selector_successor=w_succ0,
        top_k=2,
        bf16_hidden=False,
        return_details=True,
    )
    assert d2.candidate_ids[0].tolist() == [1, 4]  # unary tie -> ascending token id
    assert d2.tokens == [1, 1]  # edge tie -> lowest candidate rank
    assert d2.predecessor_tokens.tolist() == [7, 1]


def test_non_causal_local_gqa_attention_with_ring_boundaries():
    rng = np.random.default_rng(31)
    obj = object.__new__(ref.MuseDFlashDraft)
    obj.n_heads, obj.n_kv_heads, obj.head_dim, obj.value_dim = 4, 2, 4, 4
    obj.sliding_window = 3
    obj._frontier = 7
    obj._ctx_start = 2
    # Only the last three context positions 4,5,6 are live; ring slots are 1,2,0.
    obj._ctx_k = [np.zeros((3, 2, 4), dtype=np.float32)]
    obj._ctx_v = [np.zeros((3, 2, 4), dtype=np.float32)]
    ctx_k = rng.standard_normal((3, 2, 4), dtype=np.float32)
    ctx_v = rng.standard_normal((3, 2, 4), dtype=np.float32)
    obj._ctx_k[0][[1, 2, 0]] = ctx_k
    obj._ctx_v[0][[1, 2, 0]] = ctx_v
    width = 3
    positions = np.array([7, 8, 9], dtype=np.int64)
    q = rng.standard_normal((width, 4, 4), dtype=np.float32)
    k = rng.standard_normal((width, 2, 4), dtype=np.float32)
    v = rng.standard_normal((width, 2, 4), dtype=np.float32)
    got = obj._attention(0, q, k, v, positions).reshape(width, 4, 4)
    all_positions = np.array([4, 5, 6, 7, 8, 9])
    keys = np.concatenate((ctx_k, k), axis=0)
    values = np.concatenate((ctx_v, v), axis=0)
    expected = np.empty((width, 4, 4), dtype=np.float32)
    for i, pq in enumerate(positions):
        for h in range(4):
            kv = h // 2
            allowed = np.abs(all_positions - pq) < obj.sliding_window
            # Each query sees all three non-causal query columns plus the
            # context positions inside its own |distance| < S interval.
            assert int(np.count_nonzero(allowed)) == (5, 4, 3)[i]
            scores = (keys[:, kv, :] @ q[i, h]) / np.float32(2.0)
            scores = np.where(allowed, scores, np.float32(-np.inf))
            w = np.exp(scores - np.max(scores))
            w /= np.sum(w)
            expected[i, h] = w @ values[:, kv, :]
    np.testing.assert_allclose(got, expected, rtol=3e-6, atol=3e-6)
    # Context boundary: the oldest stored context at distance S is excluded.
    ctx_positions_only = all_positions[:3]
    assert int(np.count_nonzero(np.abs(ctx_positions_only - 7) < 3)) == 2
    assert int(np.count_nonzero(np.abs(ctx_positions_only - 9) < 3)) == 0


def test_tiny_full_block_forward_composition():
    rng = np.random.default_rng(37)
    d = object.__new__(ref.MuseDFlashDraft)
    h, ffn, heads, kv_heads, hd = 32, 48, 4, 2, 4
    d.n_layers, d.hidden_size, d.ffn_size = 1, h, min(ffn, h + 16)
    d.n_heads, d.n_kv_heads, d.head_dim, d.value_dim = heads, kv_heads, hd, hd
    d.eps, d.rope_theta, d.block_size, d.max_proposals = 1e-5, 10000.0, 4, 3
    d.conv_taps, d.conv_group = 2, 16
    d.sliding_window = 8
    d._frontier, d._ctx_start = 0, None
    d._ctx_k = [np.zeros((d.sliding_window, kv_heads, hd), dtype=np.float32)]
    d._ctx_v = [np.zeros((d.sliding_window, kv_heads, hd), dtype=np.float32)]
    d._inv_freq = 10000.0 ** (-2.0 * np.arange(hd // 2) / float(hd))
    ffn = d.ffn_size
    groups = h // d.conv_group
    conv_out = 2 * d.conv_taps * groups
    weights = {
        "blk.0.attn_norm.weight": rng.uniform(0.5, 1.5, h).astype(np.float32),
        "blk.0.ffn_norm.weight": rng.uniform(0.5, 1.5, h).astype(np.float32),
        "blk.0.attn_q_norm.weight": rng.uniform(0.5, 1.5, hd).astype(np.float32),
        "blk.0.attn_k_norm.weight": rng.uniform(0.5, 1.5, hd).astype(np.float32),
        "blk.0.attn_conv_base": rng.normal(0, 0.2, (2, 2, h)).astype(np.float32),
        "blk.0.ffn_conv_base": rng.normal(0, 0.2, (2, 2, h)).astype(np.float32),
        "blk.0.attn_conv_proj.weight": rng.normal(0, 0.1, (conv_out, h)).astype(np.float32),
        "blk.0.ffn_conv_proj.weight": rng.normal(0, 0.1, (conv_out, h)).astype(np.float32),
        "blk.0.attn_q.weight": rng.normal(0, 0.1, (heads * hd, h)).astype(np.float32),
        "blk.0.attn_k.weight": rng.normal(0, 0.1, (kv_heads * hd, h)).astype(np.float32),
        "blk.0.attn_v.weight": rng.normal(0, 0.1, (kv_heads * hd, h)).astype(np.float32),
        "blk.0.attn_output.weight": rng.normal(0, 0.1, (h, heads * hd)).astype(np.float32),
        "blk.0.ffn_gate.weight": rng.normal(0, 0.1, (ffn, h)).astype(np.float32),
        "blk.0.ffn_up.weight": rng.normal(0, 0.1, (ffn, h)).astype(np.float32),
        "blk.0.ffn_down.weight": rng.normal(0, 0.1, (h, ffn)).astype(np.float32),
        "output_norm.weight": rng.uniform(0.5, 1.5, h).astype(np.float32),
    }
    d._weight_cache = weights
    width = 4
    x0 = rng.standard_normal((width, h), dtype=np.float32)
    positions = np.arange(width, dtype=np.int64)
    got = d._forward_block(x0, positions)

    # Independent composition using only the separately tested math helpers.
    x = x0.copy()
    n = ref.plain_rmsnorm(x, weights["blk.0.attn_norm.weight"], d.eps)
    delta_a = (n @ weights["blk.0.attn_conv_proj.weight"].T).reshape(width, 2, 2, groups)
    prepared_a = ref.dynamic_grouped_conv_side(
        n, weights["blk.0.attn_conv_base"][0], delta_a[:, 0], d.conv_group
    )
    q = (prepared_a @ weights["blk.0.attn_q.weight"].T).reshape(width, heads, hd)
    q = ref.plain_rmsnorm(q, weights["blk.0.attn_q_norm.weight"], d.eps)
    q = ref.apply_rope_split_half(q, positions, d.rope_theta)
    k = (prepared_a @ weights["blk.0.attn_k.weight"].T).reshape(width, kv_heads, hd)
    k = ref.plain_rmsnorm(k, weights["blk.0.attn_k_norm.weight"], d.eps)
    k = ref.apply_rope_split_half(k, positions, d.rope_theta)
    v = (prepared_a @ weights["blk.0.attn_v.weight"].T).reshape(width, kv_heads, hd)
    attn = np.empty((width, heads, hd), dtype=np.float32)
    for i in range(width):
        for head in range(heads):
            kv = head // (heads // kv_heads)
            scores = (k[:, kv, :] @ q[i, head]) / np.float32(np.sqrt(hd))
            w = np.exp(scores - np.max(scores))
            w /= np.sum(w)
            attn[i, head] = w @ v[:, kv, :]
    projected_a = attn.reshape(width, heads * hd) @ weights["blk.0.attn_output.weight"].T
    y = x + ref.dynamic_grouped_conv_side(
        projected_a, weights["blk.0.attn_conv_base"][1], delta_a[:, 1], d.conv_group
    )
    m = ref.plain_rmsnorm(y, weights["blk.0.ffn_norm.weight"], d.eps)
    delta_m = (m @ weights["blk.0.ffn_conv_proj.weight"].T).reshape(width, 2, 2, groups)
    prepared_m = ref.dynamic_grouped_conv_side(
        m, weights["blk.0.ffn_conv_base"][0], delta_m[:, 0], d.conv_group
    )
    gate = prepared_m @ weights["blk.0.ffn_gate.weight"].T
    up = prepared_m @ weights["blk.0.ffn_up.weight"].T
    down = (ref.silu(gate) * up) @ weights["blk.0.ffn_down.weight"].T
    x = y + ref.dynamic_grouped_conv_side(
        down, weights["blk.0.ffn_conv_base"][1], delta_m[:, 1], d.conv_group
    )
    expected = ref.plain_rmsnorm(x, weights["output_norm.weight"], d.eps)
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)


# ---------------------------------------------------------------------------
# Optional real-weight tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not RUN_REAL, reason="set DFLASH_REF_RUN_REAL=1 to audit/run real GGUF")
def test_real_manifest_audit_and_forward():
    draft = ref.MuseDFlashDraft(REAL_GGUF, cache_weights=False)
    assert draft.n_layers == 5
    assert draft.hidden_size == 6656
    assert draft.ffn_size == 19968
    assert draft.mask_token_id == 201818
    assert len(draft.reader.tensors) == 81
    stats = ref.audit_q4_k_group256(draft.reader)
    assert stats["q4_k_tensors"] == 36
    assert stats["all_group256"], stats

    def fake_embedding(token_ids):
        ids = np.asarray(token_ids, dtype=np.float64)
        return np.sin(ids[:, None] * 0.001 + np.arange(draft.hidden_size)[None, :] * 0.01).astype(np.float32) * np.float32(0.1)

    def fake_unary(mask_hidden):
        k = mask_hidden.shape[0]
        vocab = draft.vocab_size
        # Deterministic hidden-dependent scores without allocating a real LM head.
        phase = mask_hidden[:, :8].sum(axis=1, dtype=np.float32)[:, None]
        ids = np.arange(vocab, dtype=np.float32)[None, :]
        return np.cos(ids * np.float32(0.0001) + phase).astype(np.float32)

    fake_features = (
        np.sin(np.arange(draft.feature_dim, dtype=np.float32) * np.float32(0.001))
        .astype(np.float32)[None, :]
        * np.float32(0.1)
    )
    draft.update_context(fake_features, base_pos=0)
    result = draft.propose(42, K=1, lm_head_fn=fake_unary, embedding_fn=fake_embedding, return_details=True)
    assert len(result.tokens) == 1
    assert result.hidden.shape == (2, draft.hidden_size)
    assert np.all(np.isfinite(result.mask_hidden))
