"""Small self-tests for the experimental Muse Glimmer 1.5 vision reference."""

from __future__ import annotations

import math
import os
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import muse_vision_ref as mv  # noqa: E402

DEFAULT_GGUF = HERE.parents[1] / "mmproj-7b7ccaf0d057.gguf"
GGUF_PATH = Path(os.environ.get("MUSE_VISION_REF_GGUF", str(DEFAULT_GGUF)))


def test_smart_resize_documented_examples_and_budget() -> None:
    # 1024x1280 -> 36x45 merged cells = 72x90 patches = 1008x1260 px.
    plan = mv.plan_image(1024, 1280)
    assert (plan.resized_height, plan.resized_width) == (1008, 1260)
    assert (plan.patch_height, plan.patch_width) == (72, 90)
    assert (plan.merged_height, plan.merged_width) == (36, 45)
    assert (plan.num_patches, plan.num_tokens) == (6480, 1620)

    # Public bring-up notes report 100x100 -> 4x4 merged cells = 112x112 px.
    plan = mv.plan_image(100, 100)
    assert (plan.resized_height, plan.resized_width) == (112, 112)
    assert (plan.merged_height, plan.merged_width) == (4, 4)
    assert plan.num_patches == 64 and plan.num_tokens == 16

    # 2:1 aspect is exactly representable: 36x18 merged cells -> 1008x504.
    plan = mv.plan_image(1024, 512)
    assert (plan.resized_height, plan.resized_width) == (1008, 504)
    assert plan.num_tokens == 648

    # Large square is capped at 4096 merged tokens = 128x128 patches.
    plan = mv.plan_image(4000, 4000, max_image_tokens=4096)
    assert (plan.resized_height, plan.resized_width) == (1792, 1792)
    assert (plan.patch_height, plan.patch_width) == (128, 128)
    assert plan.num_tokens == 4096

    # A deliberately small override is still respected.
    plan = mv.plan_image(4000, 4000, max_image_tokens=4)
    assert plan.num_tokens <= 4 and plan.num_tokens == 4
    assert (plan.patch_height, plan.patch_width) == (4, 4)
    with pytest.raises(ValueError):
        mv.smart_resize(0, 10)


def test_window_layout_ragged_windows_and_identity() -> None:
    layout = mv.build_window_layout(34, 36, 32)
    assert layout.window_shapes_hw == ((32, 32), (32, 4), (2, 32), (2, 4))
    lengths = [e - s for s, e in layout.segments]
    assert lengths == [1024, 128, 64, 8]
    assert layout.order.size == 34 * 36
    assert np.array_equal(np.sort(layout.order), np.arange(34 * 36))
    assert np.array_equal(layout.order[layout.inverse], np.arange(34 * 36))

    layout = mv.build_window_layout(50, 40, 32)
    assert [e - s for s, e in layout.segments] == [1024, 256, 576, 144]

    for gh, gw in ((32, 32), (16, 24), (1, 1)):
        layout = mv.build_window_layout(gh, gw, 32)
        assert layout.segments == ((0, gh * gw),)
        assert np.array_equal(layout.order, np.arange(gh * gw))


def test_position_embedding_identity_and_half_pixel_rule() -> None:
    rng = np.random.default_rng(7)
    table = rng.standard_normal((1024, 8)).astype(np.float32)
    same = mv.interpolate_position_embeddings(table, 32, 32)
    assert np.allclose(same, table, atol=0, rtol=0)

    # Single non-zero bottom-right table entry; align-corners=False + zero
    # off-table taps gives weight 0.75^2 = 0.5625 at the bottom-right of 4x4.
    corner = np.zeros((4, 1), dtype=np.float32)
    corner[3, 0] = 3.0
    out = mv.interpolate_position_embeddings(
        corner, 4, 4, pos_emb_height=2, pos_emb_width=2
    ).reshape(4, 4)
    assert out[3, 3] == pytest.approx(3.0 * 0.5625, abs=1e-6)
    assert out[0, 0] == 0.0

    # Non-square (row, col) sampling: h=2 maps exactly to the two table rows;
    # w=4 samples table columns with weights [0.75], [0.75,0.25],
    # [0.25,0.75], [0.75] (the off-table taps carry zero weight).
    t2 = np.array([[0, 100], [10, 110], [1, 101], [11, 111]], dtype=np.float32)
    out2 = mv.interpolate_position_embeddings(t2, 2, 4, pos_emb_height=2, pos_emb_width=2)
    expected = np.array(
        [
            [[0.0, 75.0], [2.5, 102.5], [7.5, 107.5], [7.5, 82.5]],
            [[0.75, 75.75], [3.5, 103.5], [8.5, 108.5], [8.25, 83.25]],
        ],
        dtype=np.float32,
    ).reshape(8, 2)
    assert np.allclose(out2, expected, atol=1e-5)


def test_axial_rope_layout_norm_and_relative_invariance() -> None:
    cos, sin = mv.vision_rope_cos_sin(3, 5, head_dim=96, theta=10000.0)
    assert cos.shape == sin.shape == (15, 96)
    assert cos.dtype == sin.dtype == np.float32

    # Verify the half-split pairing: dim 0 pairs with dim 48 (column axis),
    # dim 24 pairs with dim 72 (row axis).
    x = np.zeros((1, 1, 96), dtype=np.float32)
    x[0, 0, 0] = 1.0
    y = mv.apply_axial_rope(x, cos[0:1], sin[0:1])
    assert y[0, 0, 0] == pytest.approx(cos[0, 0], abs=1e-6)
    assert y[0, 0, 48] == pytest.approx(sin[0, 0], abs=1e-6)
    x = np.zeros((1, 1, 96), dtype=np.float32)
    x[0, 0, 24] = 1.0
    y = mv.apply_axial_rope(x, cos[0:1], sin[0:1])
    assert y[0, 0, 24] == pytest.approx(cos[0, 24], abs=1e-6)
    assert y[0, 0, 72] == pytest.approx(sin[0, 24], abs=1e-6)

    rng = np.random.default_rng(11)
    z = rng.standard_normal((4, 15, 96)).astype(np.float32)
    rz = mv.apply_axial_rope(z, cos, sin)
    assert np.allclose(np.linalg.norm(rz, axis=-1), np.linalg.norm(z, axis=-1), rtol=2e-5, atol=2e-5)

    # With the same content vector at every position, the rotated dot product
    # depends only on relative position.  Same column offset on the same row:
    q_base = rng.standard_normal(96).astype(np.float32)
    k_base = rng.standard_normal(96).astype(np.float32)
    q = np.repeat(q_base[None, :], 15, axis=0)
    k = np.repeat(k_base[None, :], 15, axis=0)
    rq = mv.apply_axial_rope(q[None], cos, sin)[0]
    rk = mv.apply_axial_rope(k[None], cos, sin)[0]
    d01 = float(rq[0] @ rk[1])
    d23 = float(rq[2] @ rk[3])
    assert d01 == pytest.approx(d23, rel=2e-5, abs=2e-5)
    # Same row offset on the same column => same dot product:
    # (row 0,col 0)->(row 1,col 0) versus (row 1,col 0)->(row 2,col 0).
    assert float(rq[0] @ rk[5]) == pytest.approx(float(rq[5] @ rk[10]), rel=2e-5, abs=2e-5)


def test_dim_major_pixel_shuffle_formula() -> None:
    gh, gw, merge, dim = 4, 6, 2, 3
    x = np.arange(gh * gw * dim, dtype=np.float32).reshape(gh * gw, dim)
    out = mv.pixel_shuffle_dim_major(x, gh, gw, merge)
    hm, wm = gh // merge, gw // merge
    assert out.shape == (hm * wm, dim * merge * merge)
    offsets = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for o in range(hm * wm):
        mr, mc = divmod(o, wm)
        for s, (dr, dc) in enumerate(offsets):
            src_row = (mr * merge + dr) * gw + (mc * merge + dc)
            for c in range(dim):
                assert out[o, merge * merge * c + s] == x[src_row, c]


def test_gguf_qk_row_restore_layout() -> None:
    p = mv.gguf_vision_qk_local_restore_permutation(96)
    assert p.shape == (96,)
    assert np.array_equal(np.sort(p), np.arange(96))
    # GGUF adjacent-pair order -> canonical [w24 | h24 | w24 | h24].
    assert p[:8].tolist() == [0, 48, 1, 49, 2, 50, 3, 51]
    assert p[48:56].tolist() == [24, 72, 25, 73, 26, 74, 27, 75]
    x = np.arange(1536, dtype=np.float32)[None, :]
    y = mv.restore_gguf_qk_to_canonical(x, num_heads=16, head_dim=96)
    for head in range(16):
        for g in range(96):
            assert y[0, head * 96 + p[g]] == x[0, head * 96 + g]


def test_prompt_expansion_contract() -> None:
    ids = mv.expanded_image_token_ids(4)
    assert ids.tolist() == [200080, 200092, 200092, 200092, 200092, 200081]
    assert mv.IMAGE_START_TOKEN_ID == 200080
    assert mv.IMAGE_END_TOKEN_ID == 200081
    assert mv.PATCH_TOKEN_ID == 200092
    layout = mv.plan_image(56, 56).to_layout_dict()
    assert layout["image_start_token_id"] == 200080
    assert layout["image_end_token_id"] == 200081
    assert layout["image_token_id"] == 200092
    assert layout["expanded_image_span_length"] == layout["num_vision_tokens"] + 2
    assert layout["patch_span_within_expanded_image_span"] == [1, layout["num_vision_tokens"] + 1]
    with pytest.raises(ValueError):
        mv.expanded_image_token_ids(0)


def test_dequantize_synthetic_blocks_and_bf16() -> None:
    # Q4_1: d=0.5, m=-1; low nibbles j, high nibbles 15-j.
    packed = bytes([j | ((15 - j) << 4) for j in range(16)])
    raw = struct.pack("<ee", 0.5, -1.0) + packed
    got = mv.dequantize_tensor(raw, (32,), mv.GGML_TYPE_Q4_1)
    expected = np.array([0.5 * j - 1.0 for j in range(16)] + [0.5 * (15 - j) - 1.0 for j in range(16)], dtype=np.float32)
    assert got.dtype == np.float32
    assert np.array_equal(got, expected)

    # Q8_0: d=0.25, signed int8 quants.
    vals = [(-1) ** i * ((i * 7) % 128) for i in range(32)]
    raw = struct.pack("<e", 0.25) + struct.pack("<32b", *vals)
    got = mv.dequantize_tensor(raw, (32,), mv.GGML_TYPE_Q8_0)
    assert np.array_equal(got, np.array(vals, dtype=np.float32) * 0.25)

    # BF16 bit patterns: 1.0, -2.0, 0.5, 0.0.
    raw = struct.pack("<4H", 0x3F80, 0xC000, 0x3F00, 0x0000)
    got = mv.dequantize_tensor(raw, (4,), mv.GGML_TYPE_BF16)
    assert np.array_equal(got, np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float32))

    # F32 is copied in GGML order.
    raw = np.array([1.5, -2.0], dtype="<f4").tobytes()
    assert np.array_equal(mv.dequantize_tensor(raw, (2,), mv.GGML_TYPE_F32), np.array([1.5, -2.0], dtype=np.float32))

    with pytest.raises(ValueError):
        mv.dequantize_tensor(b"\x00" * 4, (32,), mv.GGML_TYPE_Q4_1)
    with pytest.raises(ValueError):
        mv.dequantize_tensor(b"\x00" * 12, (8,), mv.GGML_TYPE_F32)


def test_norms_gelu_and_preprocessing_contract() -> None:
    x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    y = mv.layer_norm(x, np.array([2.0, 2.0, 2.0], np.float32), np.array([1.0, 1.0, 1.0], np.float32), eps=0.0)
    scale = 2.0 * math.sqrt(1.5)
    assert np.allclose(y, np.array([[-scale + 1.0, 1.0, scale + 1.0]], np.float32), atol=1e-5)
    r = mv.rms_norm_no_weight(np.array([[3.0, 4.0]], np.float32), eps=0.0)
    assert np.allclose(r, np.array([[3.0 / math.sqrt(12.5), 4.0 / math.sqrt(12.5)]], np.float32), atol=1e-6)
    assert np.allclose(np.sqrt(np.mean(r * r, axis=1)), 1.0, atol=1e-6)

    vals = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)
    gelu = mv.gelu_exact(vals)
    expected = np.array([0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in vals], dtype=np.float32)
    assert gelu.dtype == np.float32
    assert np.allclose(gelu, expected, atol=1e-6)

    # 56x56 synthetic image -> 4x4 patches -> four 2x2 merged cells = 4 tokens.
    yy, xx = np.mgrid[0:56, 0:56]
    pixels = np.stack([xx * 4, yy * 4, (xx + yy) * 2], axis=-1).astype(np.uint8)
    img = Image.fromarray(pixels, "RGB")
    rows, plan = mv.patchify_image(img, max_image_tokens=16)
    assert rows.shape == (16, 1176) and rows.dtype == np.float32
    assert (plan.resized_height, plan.resized_width) == (56, 56)
    assert plan.num_patches == 16 and plan.num_tokens == 4
    assert np.array_equal(rows[:, :588], rows[:, 588:])
    # Raster top-left patch, frame 0, channel R, local (0,0): pixel (0,0) R=0 -> -1.
    # Pixel (2,1) R=8 -> 8/255 normalized to 8/127.5 - 1.
    assert rows[0, 0] == pytest.approx(-1.0, abs=1e-6)
    assert rows[0, 1 * 14 + 2] == pytest.approx(8.0 / 127.5 - 1.0, abs=1e-6)
    assert rows[1, 0] == pytest.approx(14 * 4 / 127.5 - 1.0, abs=1e-6)


def test_real_gguf_tensor_table_if_available() -> None:
    if not GGUF_PATH.exists():
        pytest.skip(f"reference GGUF not present at {GGUF_PATH}")
    with mv.MMProjGGUF(GGUF_PATH) as reader:
        assert len(reader.tensors) == 810
        assert reader.type_counts() == Counter({"F32": 507, "Q4_1": 200, "Q8_0": 100, "BF16": 3})
        assert reader.data_offset == 45952
        assert reader.tensors["mm.0.weight"].dims == (6144, 4096)
        assert reader.tensors["mm.0.weight"].shape == (4096, 6144)
        assert reader.tensors["mm.0.weight"].type_name == "BF16"
        assert reader.tensors["v.blk.0.attn_v.weight"].type_name == "Q8_0"
        assert reader.tensors["v.blk.0.ffn_up.weight"].dims == (1536, 8960)
        spec = mv.load_vision_spec()
        mv.validate_supported_spec(spec)
        mv._validate_mmproj(reader, spec)


@pytest.mark.skipif(os.environ.get("MUSE_VISION_REF_FULL") != "1", reason="set MUSE_VISION_REF_FULL=1 for a real 50-layer forward")
def test_real_small_image_forward_optional() -> None:
    if not GGUF_PATH.exists():
        pytest.skip(f"reference GGUF not present at {GGUF_PATH}")
    img = Image.new("RGB", (56, 56), (128, 64, 32))
    with mv.MuseVisionReference(GGUF_PATH, max_image_tokens=16) as model:
        result = model.encode_image(img)
    assert result.embeddings.shape == (4, 6656)
    assert result.embeddings.dtype == np.float32
    assert result.embeddings.flags.c_contiguous
    assert np.isfinite(result.embeddings).all()
    assert result.layout["token_grid_hw"] == [2, 2]
    assert result.layout["patch_grid_hw"] == [4, 4]
    assert result.layout["num_vision_tokens"] == 4
    rms = np.sqrt(np.mean(result.embeddings * result.embeddings, axis=1))
    assert np.allclose(rms, 1.0, atol=1e-3)
