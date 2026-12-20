"""Experimental NumPy reference inference for the Muse Glimmer 1.5 mmproj.

This module is intentionally self-contained and read-only with respect to the
rest of Luonnotar.  It implements the static-image path of the vision tower
and its three-layer projector directly from the published architecture,
tensor shapes, and the public GGML storage formats:

    image -> smart resize -> raster patches -> patch embedding + 2-D bilinear
    position table -> LayerNorm -> 50 pre-norm transformer blocks (32x32
    window attention or full attention, axial 2-D RoPE, exact GELU MLP) ->
    LayerNorm -> dim-major 2x2 pixel shuffle -> 3-layer GELU MLP projector ->
    weightless RMSNorm -> [num_tokens, 6656] float32.

Only static images are supported.  Each still is repeated across the two
temporal patch slots, as the official processor does.  Weights are read
directly from the GGUF file and dequantized on demand; no conversion or
existing inference implementation is used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence

import numpy as np
from PIL import Image

try:  # SciPy is only used for a vectorized, exact erf; the computation is NumPy.
    from scipy.special import erf as _erf_vec
except Exception:  # pragma: no cover - exercised only on minimal installations
    _erf_vec = None


# ---------------------------------------------------------------------------
# GGML / GGUF constants and tensor reading
# ---------------------------------------------------------------------------

# The sidecar .tensors.json in the workspace mislabels types 8 and 30.  These
# are the authoritative numeric codes from the supplied ggml.h.
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# ggml_type -> (human name, block size in elements, bytes per block)
GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    GGML_TYPE_F32: ("F32", 1, 4),
    GGML_TYPE_F16: ("F16", 1, 2),
    GGML_TYPE_Q4_1: ("Q4_1", 32, 20),
    GGML_TYPE_Q8_0: ("Q8_0", 32, 34),
    GGML_TYPE_BF16: ("BF16", 1, 2),
}

# These structured dtypes mirror block_q4_1 and block_q8_0 in ggml-common.h.
_Q4_1_DTYPE = np.dtype([("d", "<f2"), ("m", "<f2"), ("qs", "u1", (16,))])
_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
assert _Q4_1_DTYPE.itemsize == 20
assert _Q8_0_DTYPE.itemsize == 34


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"unexpected end of GGUF file: wanted {size} bytes, got {len(data)}")
    return data


def _read_struct(stream: BinaryIO, fmt: str) -> tuple[Any, ...]:
    return struct.unpack(fmt, _read_exact(stream, struct.calcsize(fmt)))


def _read_gguf_string(stream: BinaryIO) -> str:
    (length,) = _read_struct(stream, "<Q")
    return _read_exact(stream, length).decode("utf-8")


def _read_gguf_value(stream: BinaryIO, type_id: int) -> Any:
    """Read one GGUF v3 metadata value.

    Type ids follow the GGUF specification: 0..7 are uint8/int8/uint16/int16/
    uint32/int32/float32/bool, 8 is a length-prefixed string, 9 is an array,
    and 10..12 are uint64/int64/float64.
    """

    scalar_formats = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }
    if type_id in scalar_formats:
        return _read_struct(stream, scalar_formats[type_id])[0]
    if type_id == 8:
        return _read_gguf_string(stream)
    if type_id == 9:
        elem_type, count = _read_struct(stream, "<IQ")
        return [_read_gguf_value(stream, elem_type) for _ in range(count)]
    raise ValueError(f"unsupported GGUF metadata value type {type_id}")


def ggml_tensor_nbytes(dims: Sequence[int], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPE_INFO:
        raise ValueError(f"unsupported GGML tensor type code {ggml_type}")
    _, block_size, type_size = GGML_TYPE_INFO[ggml_type]
    numel = math.prod(int(x) for x in dims)
    if dims and int(dims[0]) % block_size != 0:
        raise ValueError(
            f"innermost dimension {dims[0]} is not a multiple of block size "
            f"{block_size} for {GGML_TYPE_INFO[ggml_type][0]}"
        )
    if numel % block_size != 0:
        raise ValueError(f"element count {numel} is not divisible by block size {block_size}")
    return (numel // block_size) * type_size


def _dequant_q4_1(raw: bytes | memoryview, n_blocks: int) -> np.ndarray:
    # block_q4_1: fp16 d, fp16 m, 16 packed bytes.  Low nibbles are elements
    # 0..15 and high nibbles are elements 16..31.  x = d * q + m.
    blocks = np.frombuffer(raw, dtype=_Q4_1_DTYPE, count=n_blocks)
    d = blocks["d"].astype(np.float32)
    m = blocks["m"].astype(np.float32)
    qs = blocks["qs"]
    out = np.empty((n_blocks, 32), dtype=np.float32)
    out[:, :16] = (qs & np.uint8(0x0F)).astype(np.float32)
    out[:, 16:] = (qs >> np.uint8(4)).astype(np.float32)
    out *= d[:, None]
    out += m[:, None]
    return out.reshape(-1)


def _dequant_q8_0(raw: bytes | memoryview, n_blocks: int) -> np.ndarray:
    # block_q8_0: fp16 d, 32 signed bytes.  x = d * q.
    blocks = np.frombuffer(raw, dtype=_Q8_0_DTYPE, count=n_blocks)
    d = blocks["d"].astype(np.float32)
    qs = blocks["qs"].astype(np.float32)
    qs *= d[:, None]
    return qs.reshape(-1)


def _dequant_bf16(raw: bytes | memoryview) -> np.ndarray:
    # BF16 is the top 16 bits of an IEEE-754 float32.  Left-shifting the bits
    # is an exact conversion for every finite, infinite, and NaN bit pattern.
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    bits <<= np.uint32(16)
    return bits.view("<f4").copy()


def dequantize_tensor(raw: bytes | memoryview, dims: Sequence[int], ggml_type: int) -> np.ndarray:
    """Dequantize one GGML tensor into a flat C-order float32 NumPy array.

    GGML stores the innermost dimension (dims[0]) contiguously.  Reshaping the
    result to ``tuple(reversed(dims))`` therefore yields the conventional
    PyTorch-style tensor layout, e.g. a linear weight as [out_features,
    in_features].
    """

    dims = tuple(int(x) for x in dims)
    numel = math.prod(dims)
    expected_bytes = ggml_tensor_nbytes(dims, ggml_type)
    if len(raw) != expected_bytes:
        raise ValueError(f"raw tensor has {len(raw)} bytes, expected {expected_bytes}")
    _, block_size, _ = GGML_TYPE_INFO[ggml_type]
    n_blocks = numel // block_size

    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if ggml_type == GGML_TYPE_Q4_1:
        return _dequant_q4_1(raw, n_blocks)
    if ggml_type == GGML_TYPE_Q8_0:
        return _dequant_q8_0(raw, n_blocks)
    if ggml_type == GGML_TYPE_BF16:
        return _dequant_bf16(raw)
    raise AssertionError(f"unhandled GGML type {ggml_type}")


@dataclass(frozen=True)
class GGMLTensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int  # relative to the start of the tensor-data section
    abs_offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPE_INFO[self.ggml_type][0]

    @property
    def shape(self) -> tuple[int, ...]:
        """Logical PyTorch/NumPy shape (GGML dims reversed)."""
        return tuple(reversed(self.dims))

    @property
    def numel(self) -> int:
        return math.prod(self.dims)


class MMProjGGUF:
    """Minimal GGUF v3 reader for the Muse Glimmer 1.5 mmproj file."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._fh: BinaryIO | None = open(self.path, "rb")
        try:
            self.metadata, self.tensors, self.data_offset, self.file_size = self._parse()
        except Exception:
            self._fh.close()
            self._fh = None
            raise

    def _parse(self) -> tuple[dict[str, Any], dict[str, GGMLTensorInfo], int, int]:
        assert self._fh is not None
        fh = self._fh
        magic = _read_exact(fh, 4)
        if magic != b"GGUF":
            raise ValueError(f"{self.path} is not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = _read_struct(fh, "<IQQ")
        if version != 3:
            raise ValueError(f"unsupported GGUF version {version}; this reader expects v3")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            (value_type,) = _read_struct(fh, "<I")
            metadata[key] = _read_gguf_value(fh, value_type)

        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"invalid GGUF alignment {alignment}")
        raw_infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            name = _read_gguf_string(fh)
            (n_dims,) = _read_struct(fh, "<I")
            dims = tuple(int(x) for x in _read_struct(fh, "<" + "Q" * n_dims))
            ggml_type, offset = _read_struct(fh, "<IQ")
            raw_infos.append((name, dims, int(ggml_type), int(offset)))

        data_offset = (fh.tell() + alignment - 1) // alignment * alignment
        try:
            file_size = os.fstat(fh.fileno()).st_size
        except (AttributeError, OSError):
            file_size = os.path.getsize(self.path)

        tensors: dict[str, GGMLTensorInfo] = {}
        for name, dims, ggml_type, offset in raw_infos:
            if name in tensors:
                raise ValueError(f"duplicate tensor name {name!r}")
            nbytes = ggml_tensor_nbytes(dims, ggml_type)
            abs_offset = data_offset + offset
            if abs_offset + nbytes > file_size:
                raise ValueError(
                    f"tensor {name!r} needs bytes [{abs_offset}, {abs_offset + nbytes}) "
                    f"but file has only {file_size} bytes (download still in progress?)"
                )
            tensors[name] = GGMLTensorInfo(
                name=name,
                dims=dims,
                ggml_type=ggml_type,
                offset=offset,
                abs_offset=abs_offset,
                nbytes=nbytes,
            )
        return metadata, tensors, data_offset, file_size

    def raw_tensor_bytes(self, name: str) -> bytes:
        if self._fh is None:
            raise ValueError("GGUF reader is closed")
        info = self.tensors[name]
        self._fh.seek(info.abs_offset)
        return _read_exact(self._fh, info.nbytes)

    def get_tensor(self, name: str) -> np.ndarray:
        """Return one dequantized tensor in logical shape ``info.shape``."""

        info = self.tensors[name]
        flat = dequantize_tensor(self.raw_tensor_bytes(name), info.dims, info.ggml_type)
        return flat.reshape(info.shape)

    def type_counts(self) -> Counter[str]:
        return Counter(info.type_name for info in self.tensors.values())

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "MMProjGGUF":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Architecture specification and GGUF validation
# ---------------------------------------------------------------------------

WINDOW_SIZE = 32
TEXT_HIDDEN_SIZE = 6656
PROJECTOR_HIDDEN_SIZE = 4096
# Official tokenizer.json added-token ids used by the current chat template
# and MuseGlimmerProcessor.  <|image|> (200090) is NOT emitted by the template.
IMAGE_START_TOKEN_ID = 200080  # "<|image_start|>"
IMAGE_END_TOKEN_ID = 200081  # "<|image_end|>"
PATCH_TOKEN_ID = 200092  # "<|patch|>", also config.image_token_id


def _default_layer_types(num_layers: int) -> tuple[str, ...]:
    # Every fourth block counted from 1, plus the final block, is global.
    return tuple(
        "full_attention"
        if ((i + 1) % 4 == 0 or i == num_layers - 1)
        else "window_attention"
        for i in range(num_layers)
    )


@dataclass(frozen=True)
class VisionSpec:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 50
    num_attention_heads: int = 16
    hidden_act: str = "gelu"
    patch_size: int = 14
    patch_temporal: int = 2
    merge_size: int = 2
    pos_emb_height: int = 32
    pos_emb_width: int = 32
    layer_norm_eps: float = 1e-5
    layer_types: tuple[str, ...] = _default_layer_types(50)
    rope_theta: float = 10000.0
    use_ij_pos_encoding: bool = True
    out_hidden_size: int = 6144
    projector_hidden_size: int = 4096
    projector_hidden_act: str = "gelu"
    text_hidden_size: int = TEXT_HIDDEN_SIZE
    rms_norm_eps: float = 1e-5
    window_size: int = WINDOW_SIZE

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


def load_vision_spec(config_path: str | os.PathLike[str] | None = None) -> VisionSpec:
    """Load the official config.json, or return the fixed 1.5 defaults."""

    if config_path is None:
        return VisionSpec()
    root = json.loads(Path(config_path).read_text(encoding="utf-8"))
    vc = root.get("vision_config", root)
    text_cfg = root.get("text_config", {})
    layer_types = tuple(vc.get("layer_types") or _default_layer_types(int(vc.get("num_hidden_layers", 50))))
    rope_theta = float(vc.get("rope_parameters", {}).get("rope_theta", 10000.0))
    return VisionSpec(
        hidden_size=int(vc.get("hidden_size", 1536)),
        intermediate_size=int(vc.get("intermediate_size", 8960)),
        num_hidden_layers=int(vc.get("num_hidden_layers", 50)),
        num_attention_heads=int(vc.get("num_attention_heads", 16)),
        hidden_act=str(vc.get("hidden_act", "gelu")),
        patch_size=int(vc.get("patch_size", 14)),
        patch_temporal=int(vc.get("patch_temporal", 2)),
        merge_size=int(vc.get("merge_size", 2)),
        pos_emb_height=int(vc.get("pos_emb_height", 32)),
        pos_emb_width=int(vc.get("pos_emb_width", 32)),
        layer_norm_eps=float(vc.get("layer_norm_eps", 1e-5)),
        layer_types=layer_types,
        rope_theta=rope_theta,
        use_ij_pos_encoding=bool(vc.get("use_ij_pos_encoding", True)),
        out_hidden_size=int(root.get("out_hidden_size", 6144)),
        projector_hidden_size=int(root.get("projector_hidden_size", 4096)),
        projector_hidden_act=str(root.get("projector_hidden_act", "gelu")),
        text_hidden_size=int(text_cfg.get("hidden_size", TEXT_HIDDEN_SIZE)),
        rms_norm_eps=float(text_cfg.get("rms_norm_eps", 1e-5)),
        window_size=int(vc.get("pos_emb_height", 32)),
    )


def validate_supported_spec(spec: VisionSpec) -> None:
    expected = {
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 50,
        "num_attention_heads": 16,
        "hidden_act": "gelu",
        "patch_size": 14,
        "patch_temporal": 2,
        "merge_size": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "text_hidden_size": 6656,
        "use_ij_pos_encoding": True,
        "window_size": 32,
    }
    for field, wanted in expected.items():
        got = getattr(spec, field)
        if got != wanted:
            raise NotImplementedError(f"{field}={got!r} is not supported; Muse Glimmer 1.5 needs {wanted!r}")
    if len(spec.layer_types) != spec.num_hidden_layers:
        raise ValueError("vision_config.layer_types must have one entry per layer")
    if any(t not in ("window_attention", "full_attention") for t in spec.layer_types):
        raise ValueError(f"unexpected layer type in {spec.layer_types!r}")
    if spec.head_dim % 4 != 0:
        raise ValueError("head_dim must be divisible by four for axial 2-D RoPE")
    if spec.layer_types != _default_layer_types(spec.num_hidden_layers):
        raise NotImplementedError("only the released 50-layer 3:1+last full-attention schedule is supported")
    for eps in (spec.layer_norm_eps, spec.rms_norm_eps):
        if not math.isclose(eps, 1e-5, rel_tol=1e-4, abs_tol=1e-9):
            raise NotImplementedError(f"unexpected epsilon {eps}; released model uses 1e-5")
    if not math.isclose(spec.rope_theta, 10000.0, rel_tol=1e-9):
        raise NotImplementedError(f"unexpected vision RoPE theta {spec.rope_theta}; expected 10000")


def _validate_mmproj(reader: MMProjGGUF, spec: VisionSpec) -> None:
    md = reader.metadata
    wanted_scalars = {
        "general.architecture": "clip",
        "general.type": "mmproj",
        "clip.has_vision_encoder": True,
        "clip.vision.projection_dim": 6656,
        "clip.vision.patch_size": 14,
        "clip.vision.embedding_length": 1536,
        "clip.vision.feed_forward_length": 8960,
        "clip.vision.block_count": 50,
        "clip.vision.attention.head_count": 16,
        "clip.vision.spatial_merge_size": 2,
        "clip.use_gelu": True,
        "clip.vision.projector_type": "muse-glimmer-1.5",
    }
    for key, wanted in wanted_scalars.items():
        got = md.get(key)
        if got != wanted:
            raise ValueError(f"unexpected GGUF metadata {key}: {got!r} (expected {wanted!r})")
    if not math.isclose(float(md["clip.vision.attention.layer_norm_epsilon"]), spec.layer_norm_eps, rel_tol=1e-5):
        raise ValueError("GGUF LayerNorm epsilon disagrees with the vision config")
    for key in ("clip.vision.image_mean", "clip.vision.image_std"):
        vals = md.get(key)
        if vals is None or len(vals) != 3 or any(abs(float(v) - 0.5) > 1e-6 for v in vals):
            raise ValueError(f"unexpected {key}: {vals!r}")

    h = spec.hidden_size
    ffn = spec.intermediate_size
    p = spec.patch_size
    pos_hw = spec.pos_emb_height * spec.pos_emb_width
    expected: dict[str, tuple[tuple[int, ...], set[int]]] = {
        "v.patch_embd.weight": ((p, p, 3, h), {GGML_TYPE_F32}),
        "v.patch_embd.weight.1": ((p, p, 3, h), {GGML_TYPE_F32}),
        "v.pre_ln.weight": ((h,), {GGML_TYPE_F32}),
        "v.pre_ln.bias": ((h,), {GGML_TYPE_F32}),
        "v.post_ln.weight": ((h,), {GGML_TYPE_F32}),
        "v.post_ln.bias": ((h,), {GGML_TYPE_F32}),
        "v.position_embd.weight": ((h, pos_hw), {GGML_TYPE_F32}),
        "mm.0.weight": ((spec.out_hidden_size, spec.projector_hidden_size), {GGML_TYPE_BF16}),
        "mm.1.weight": ((spec.projector_hidden_size, spec.projector_hidden_size), {GGML_TYPE_BF16}),
        "mm.2.weight": ((spec.projector_hidden_size, spec.text_hidden_size), {GGML_TYPE_BF16}),
    }
    for i in range(spec.num_hidden_layers):
        pre = f"v.blk.{i}."
        expected[pre + "ln1.weight"] = ((h,), {GGML_TYPE_F32})
        expected[pre + "ln1.bias"] = ((h,), {GGML_TYPE_F32})
        expected[pre + "ln2.weight"] = ((h,), {GGML_TYPE_F32})
        expected[pre + "ln2.bias"] = ((h,), {GGML_TYPE_F32})
        for name in ("q", "k", "out"):
            expected[pre + f"attn_{name}.weight"] = ((h, h), {GGML_TYPE_Q4_1})
            expected[pre + f"attn_{name}.bias"] = ((h,), {GGML_TYPE_F32})
        expected[pre + "attn_v.weight"] = ((h, h), {GGML_TYPE_Q8_0})
        expected[pre + "attn_v.bias"] = ((h,), {GGML_TYPE_F32})
        expected[pre + "ffn_up.weight"] = ((h, ffn), {GGML_TYPE_Q4_1})
        expected[pre + "ffn_up.bias"] = ((ffn,), {GGML_TYPE_F32})
        expected[pre + "ffn_down.weight"] = ((ffn, h), {GGML_TYPE_Q8_0})
        expected[pre + "ffn_down.bias"] = ((h,), {GGML_TYPE_F32})

    missing = sorted(set(expected) - set(reader.tensors))
    if missing:
        raise ValueError(f"GGUF is missing {len(missing)} required tensors, first: {missing[:5]}")
    for name, (dims, types) in expected.items():
        info = reader.tensors[name]
        if info.dims != dims:
            raise ValueError(f"tensor {name}: dims {info.dims} != expected {dims}")
        if info.ggml_type not in types:
            raise ValueError(f"tensor {name}: type {info.type_name}({info.ggml_type}) not in {sorted(types)}")
    if len(reader.tensors) != len(expected):
        extra = sorted(set(reader.tensors) - set(expected))
        raise ValueError(f"unexpected extra tensors in GGUF: {extra[:5]}")
    counts = reader.type_counts()
    if counts != Counter({"F32": 507, "Q4_1": 200, "Q8_0": 100, "BF16": 3}):
        raise ValueError(f"unexpected tensor type counts {counts}")


# ---------------------------------------------------------------------------
# Image planning, resizing, normalization, and raster patchification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImagePlan:
    original_height: int
    original_width: int
    resized_height: int
    resized_width: int
    patch_height: int
    patch_width: int
    merged_height: int
    merged_width: int

    @property
    def num_patches(self) -> int:
        return self.patch_height * self.patch_width

    @property
    def num_tokens(self) -> int:
        return self.merged_height * self.merged_width

    def to_layout_dict(
        self,
        *,
        output_dim: int = TEXT_HIDDEN_SIZE,
        patch_size: int = 14,
        merge_size: int = 2,
        temporal_patch_size: int = 2,
        window_size: int = WINDOW_SIZE,
        applied_output_norm: bool | None = None,
    ) -> dict[str, Any]:
        layout: dict[str, Any] = {
            "original_size_wh": [self.original_width, self.original_height],
            "resized_size_wh": [self.resized_width, self.resized_height],
            "patch_grid_hw": [self.patch_height, self.patch_width],
            "token_grid_hw": [self.merged_height, self.merged_width],
            "num_patches": self.num_patches,
            "num_vision_tokens": self.num_tokens,
            "output_dim": int(output_dim),
            "patch_size": int(patch_size),
            "merge_size": int(merge_size),
            "temporal_patch_size": int(temporal_patch_size),
            "window_size": int(window_size),
            "static_temporal_copies": int(temporal_patch_size),
            "patch_order": "raster row-major over patch (row, col)",
            "token_order": "raster row-major over merged (row, col) cells",
            "merge_subpatch_order": ["top-left", "top-right", "bottom-left", "bottom-right"],
            "merge_channel_order": "dim-major: for each hidden channel, its four sub-patches in row-major 2x2 order",
            "image_start_token_id": IMAGE_START_TOKEN_ID,
            "image_end_token_id": IMAGE_END_TOKEN_ID,
            "image_token_id": PATCH_TOKEN_ID,
            "prompt_expansion": "bare <|patch|> -> <|image_start|> + N * <|patch|> + <|image_end|>",
            "expanded_image_span_length": self.num_tokens + 2,
            "patch_span_within_expanded_image_span": [1, 1 + self.num_tokens],
            "embedding_row_order": "row k is the k-th merged cell in token_order; place rows at prompt offsets +1..+N after the image_start token",
        }
        if applied_output_norm is not None:
            layout["applied_output_norm"] = bool(applied_output_norm)
        return layout


def expanded_image_token_ids(num_vision_tokens: int) -> np.ndarray:
    """Return the processor-expanded prompt ids for one static image.

    The chat template renders one image as a single bare <|patch|> (200092).
    The processor replaces that placeholder by [<|image_start|>] (200080) +
    N copies of <|patch|> (200092) + [<|image_end|>] (200081), where
    N = num_vision_tokens = merged_height * merged_width.  The N embedding
    rows align, in order, with the N patch tokens in this returned span.
    """

    n = int(num_vision_tokens)
    if n <= 0:
        raise ValueError("num_vision_tokens must be positive")
    ids = np.empty(n + 2, dtype=np.int64)
    ids[0] = IMAGE_START_TOKEN_ID
    ids[1:-1] = PATCH_TOKEN_ID
    ids[-1] = IMAGE_END_TOKEN_ID
    return ids


def smart_resize(
    height: int,
    width: int,
    *,
    max_image_tokens: int = 4096,
    patch_size: int = 14,
    merge_size: int = 2,
) -> tuple[int, int]:
    """Return ``(resized_height, resized_width)`` in pixels.

    The budget is in *merged* image tokens, one token per
    ``patch_size * merge_size`` pixel cell.  The ideal aspect-preserving cell
    grid is shrunk if it exceeds the budget; then the floor/ceil combinations
    that fit are compared by aspect-ratio error.  Ties prefer the larger grid
    (the public notes report 100x100 -> 4x4 cells = 112x112 pixels).
    """

    height, width = int(height), int(width)
    max_image_tokens = int(max_image_tokens)
    if height <= 0 or width <= 0:
        raise ValueError("image height and width must be positive")
    if max_image_tokens <= 0:
        raise ValueError("max_image_tokens must be positive")
    if patch_size <= 0 or merge_size <= 0:
        raise ValueError("patch_size and merge_size must be positive")

    unit = patch_size * merge_size
    ideal_h = height / unit
    ideal_w = width / unit
    area = ideal_h * ideal_w
    if area > max_image_tokens:
        scale = math.sqrt(max_image_tokens / area)
        ideal_h *= scale
        ideal_w *= scale

    lo_h = max(1, math.floor(ideal_h))
    hi_h = max(1, math.ceil(ideal_h))
    lo_w = max(1, math.floor(ideal_w))
    hi_w = max(1, math.ceil(ideal_w))
    candidates = {(h, w) for h in (lo_h, hi_h) for w in (lo_w, hi_w)}
    valid = [(h, w) for h, w in candidates if h * w <= max_image_tokens]
    if not valid:
        # Only reachable for extremely thin aspect ratios where even 1 x cap
        # is less elongated than the source.  Keep orientation and budget.
        if width >= height:
            cells_h, cells_w = 1, max_image_tokens
        else:
            cells_h, cells_w = max_image_tokens, 1
    else:
        source_aspect = width / height

        def rank(cell: tuple[int, int]) -> tuple[float, int, int, int]:
            h, w = cell
            error = abs((w / h) / source_aspect - 1.0)
            # Ties: larger area first, then the lexicographically larger grid.
            return (error, -(h * w), -h, -w)

        cells_h, cells_w = min(valid, key=rank)
    return cells_h * unit, cells_w * unit


def plan_image(
    height: int,
    width: int,
    *,
    max_image_tokens: int = 4096,
    patch_size: int = 14,
    merge_size: int = 2,
) -> ImagePlan:
    height, width = int(height), int(width)
    resized_h, resized_w = smart_resize(
        height,
        width,
        max_image_tokens=max_image_tokens,
        patch_size=patch_size,
        merge_size=merge_size,
    )
    patch_h = resized_h // patch_size
    patch_w = resized_w // patch_size
    if patch_h % merge_size or patch_w % merge_size:
        raise AssertionError("resized grid must be divisible by merge_size")
    merged_h = patch_h // merge_size
    merged_w = patch_w // merge_size
    if merged_h * merged_w > max_image_tokens:
        raise AssertionError("smart_resize exceeded the merged-token budget")
    return ImagePlan(
        original_height=height,
        original_width=width,
        resized_height=resized_h,
        resized_width=resized_w,
        patch_height=patch_h,
        patch_width=patch_w,
        merged_height=merged_h,
        merged_width=merged_w,
    )


def _as_rgb_image(image: Image.Image | str | os.PathLike[str]) -> Image.Image:
    if isinstance(image, Image.Image):
        return image if image.mode == "RGB" else image.convert("RGB")
    with Image.open(image) as opened:
        return opened.convert("RGB")


def _patchify_rgb(
    rgb: Image.Image,
    plan: ImagePlan,
    *,
    patch_size: int,
    temporal_patch_size: int,
    image_mean: Sequence[float],
    image_std: Sequence[float],
) -> np.ndarray:
    """Resize/normalize an RGB image and return rows ``[N, T*C*P*P]``.

    Row order is raster ``(patch_row, patch_col)``.  Within a row the values
    are ``(temporal, channel, patch_row, patch_col)``; the static image fills
    every temporal slot (two identical frames for patch_temporal=2).
    """

    if rgb.size != (plan.original_width, plan.original_height):
        raise ValueError(
            "ImagePlan was built for a different input size: "
            f"plan={plan.original_width}x{plan.original_height}, image={rgb.width}x{rgb.height}"
        )
    if rgb.mode != "RGB":
        rgb = rgb.convert("RGB")
    resized = rgb.resize((plan.resized_width, plan.resized_height), resample=Image.Resampling.LANCZOS)

    mean = np.asarray(image_mean, dtype=np.float32)
    std = np.asarray(image_std, dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,):
        raise ValueError("image_mean and image_std must each contain three channel values")
    arr = np.asarray(resized, dtype=np.float32)
    # Do_rescale (1/255) followed by do_normalize ((x - mean) / std).
    arr = arr * np.float32(1.0 / 255.0)
    arr -= mean[None, None, :]
    arr /= std[None, None, :]
    arr = np.ascontiguousarray(arr.transpose(2, 0, 1))  # C, H, W

    c = 3
    p = patch_size
    ph, pw = plan.patch_height, plan.patch_width
    p_h, p_w = ph * p, pw * p
    if arr.shape != (c, p_h, p_w):
        raise AssertionError(f"unexpected normalized image shape {arr.shape}")
    # (C, H, W) -> (C, ph, p, pw, p) -> (ph, pw, C, p, p) -> raster rows.
    patches = arr.reshape(c, ph, p, pw, p).transpose(1, 3, 0, 2, 4)
    frame_rows = np.ascontiguousarray(patches).reshape(ph * pw, c * p * p)  # (C, P, P) per row
    # Static image: every temporal slot receives the same normalized frame.
    patch_rows = np.concatenate([frame_rows for _ in range(temporal_patch_size)], axis=1)
    return np.ascontiguousarray(patch_rows, dtype=np.float32)


def patchify_image(
    image: Image.Image | str | os.PathLike[str],
    *,
    max_image_tokens: int = 4096,
    patch_size: int = 14,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    image_mean: Sequence[float] = (0.5, 0.5, 0.5),
    image_std: Sequence[float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, ImagePlan]:
    """Public preprocessing helper returning ``(patch_rows, plan)``."""

    rgb = _as_rgb_image(image)
    plan = plan_image(
        rgb.height,
        rgb.width,
        max_image_tokens=max_image_tokens,
        patch_size=patch_size,
        merge_size=merge_size,
    )
    rows = _patchify_rgb(
        rgb,
        plan,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        image_mean=image_mean,
        image_std=image_std,
    )
    return rows, plan


# ---------------------------------------------------------------------------
# Core numerical operations
# ---------------------------------------------------------------------------


def _erf_array(x: np.ndarray) -> np.ndarray:
    if _erf_vec is not None:
        return _erf_vec(x)
    # Fallback: math.erf is exact to double precision, just slower.
    return np.vectorize(math.erf, otypes=[np.float32])(x)


def gelu_exact(x: np.ndarray) -> np.ndarray:
    """Exact erf GELU: 0.5*x*(1 + erf(x/sqrt(2)))."""

    x = np.asarray(x, dtype=np.float32)
    inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
    out = np.float32(0.5) * x * (np.float32(1.0) + _erf_array(x * inv_sqrt2))
    return out.astype(np.float32, copy=False)


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True, dtype=np.float32)
    normed = diff / np.sqrt(var + np.float32(eps))
    return (normed * np.asarray(weight, dtype=np.float32) + np.asarray(bias, dtype=np.float32)).astype(
        np.float32, copy=False
    )


def rms_norm_no_weight(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean_sq = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    return (x / np.sqrt(mean_sq + np.float32(eps))).astype(np.float32, copy=False)


def _half_pixel_axis(length: int, table_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear taps/weights for one axis with align-corners=False centres.

    Sample centre for output index i is (i + 0.5) * (table_size / length) -
    0.5.  A tap outside [0, table_size) gets exactly zero weight (its index
    is clamped only to keep the gather in bounds).  This deliberately does
    NOT edge-replicate: for an upsample by 2 the border row has total weight
    0.75 and the bottom-right corner of a 4x4 grid over a 2x2 table receives
    0.5625 of the source corner.
    """

    src = (np.arange(length, dtype=np.float64) + 0.5) * (table_size / length) - 0.5
    lo = np.floor(src).astype(np.int64)
    frac = src - lo
    hi = lo + 1
    w_lo = np.where((lo >= 0) & (lo < table_size), 1.0 - frac, 0.0)
    w_hi = np.where((hi >= 0) & (hi < table_size), frac, 0.0)
    return np.clip(lo, 0, table_size - 1), np.clip(hi, 0, table_size - 1), w_lo, w_hi


def interpolate_position_embeddings(
    table: np.ndarray,
    grid_height: int,
    grid_width: int,
    *,
    pos_emb_height: int = 32,
    pos_emb_width: int = 32,
) -> np.ndarray:
    """Bilinearly sample the learned 32x32 position table in (row, col) order.

    Implements Muse Glimmer 1.5's row-major ``ij`` encoding: height/rows map to
    table rows and width/columns map to table columns.  For non-square grids
    the two target axes must never be swapped.
    """

    table = np.asarray(table, dtype=np.float32)
    if table.ndim == 2:
        if table.shape[0] != pos_emb_height * pos_emb_width:
            raise ValueError("2-D position table must have pos_emb_height*pos_emb_width rows")
        hidden = table.shape[1]
        table_3d = table.reshape(pos_emb_height, pos_emb_width, hidden)
    elif table.ndim == 3:
        hidden = table.shape[2]
        if table.shape[:2] != (pos_emb_height, pos_emb_width):
            raise ValueError(f"position table grid {table.shape[:2]} != {(pos_emb_height, pos_emb_width)}")
        table_3d = table
    else:
        raise ValueError(f"position table must be 2-D or 3-D, got shape {table.shape}")

    gh, gw = int(grid_height), int(grid_width)
    if gh <= 0 or gw <= 0:
        raise ValueError("grid dimensions must be positive")
    y0, y1, wy0, wy1 = _half_pixel_axis(gh, pos_emb_height)
    x0, x1, wx0, wx1 = _half_pixel_axis(gw, pos_emb_width)

    out = np.zeros((gh, gw, hidden), dtype=np.float32)
    # Four bilinear taps.  Keep the weights in float64 until multiplication
    # and accumulate in float32, matching the precision of the residual stream.
    for ys, wys in ((y0, wy0), (y1, wy1)):
        for xs, wxs in ((x0, wx0), (x1, wx1)):
            w = (wys[:, None] * wxs[None, :]).astype(np.float32)
            out += w[:, :, None] * table_3d[ys[:, None], xs[None, :], :]
    return out.reshape(gh * gw, hidden)


def vision_rope_cos_sin(
    grid_height: int, grid_width: int, *, head_dim: int = 96, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Axial 2-D RoPE cos/sin for raster tokens, one-indexed (col, row).

    A head of dimension D is split into two axes of D/2 dims each.  With the
    half-split rotation pairing dim i with i + D/2, the 96-dim vector is laid
    out as [24 column freqs | 24 row freqs | 24 column freqs | 24 row freqs].
    The inverse frequencies are theta^(-2k/(D/2)) for k = 0..D/4-1.
    """

    gh, gw = int(grid_height), int(grid_width)
    if gh <= 0 or gw <= 0:
        raise ValueError("grid dimensions must be positive")
    if head_dim % 4 != 0:
        raise ValueError("head_dim must be divisible by 4")
    axis_dim = head_dim // 2  # 48 dims per spatial axis
    n_freq = axis_dim // 2  # 24 rotated frequency pairs per axis
    inv_freq = 1.0 / (theta ** (np.arange(0, axis_dim, 2, dtype=np.float64) / axis_dim))

    # Raster order: rows slowest, columns fastest.  Positions are 1-indexed.
    angles_w = (np.arange(gw, dtype=np.float64) + 1.0)[None, :, None] * inv_freq[None, None, :]
    angles_w = np.broadcast_to(angles_w, (gh, gw, n_freq)).reshape(-1, n_freq)
    angles_h = (np.arange(gh, dtype=np.float64) + 1.0)[:, None, None] * inv_freq[None, None, :]
    angles_h = np.broadcast_to(angles_h, (gh, gw, n_freq)).reshape(-1, n_freq)
    freqs = np.concatenate([angles_w, angles_h, angles_w, angles_h], axis=-1)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def apply_axial_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply half-split RoPE to ``x`` shaped ``[..., tokens, head_dim]``."""

    x = np.asarray(x, dtype=np.float32)
    cos = np.asarray(cos, dtype=np.float32)
    sin = np.asarray(sin, dtype=np.float32)
    half = x.shape[-1] // 2
    rotated = np.concatenate((-x[..., half:], x[..., :half]), axis=-1)
    out = x * cos + rotated * sin
    return out.astype(np.float32, copy=False)


def gguf_vision_qk_local_restore_permutation(head_dim: int = 96) -> np.ndarray:
    """Return the per-head GGUF -> canonical permutation for attention Q/K.

    The released GGUF's Q and K rows (and their biases) are reordered inside
    every 96-dim head for an adjacent-pair RoPE kernel:

        GGUF:      [w0c, w0s, w1c, w1s, ..., w23c, w23s,
                    h0c, h0s, h1c, h1s, ..., h23c, h23s]
        canonical: [w0c..w23c, h0c..h23c, w0s..w23s, h0s..h23s]

    ``perm[g] = c`` means GGUF head coordinate g corresponds to canonical
    coordinate c.  V, attention output projection, MLP, patch, position, and
    projector tensors are already in canonical layout and are NOT permuted.
    """

    if head_dim % 4 != 0:
        raise ValueError("head_dim must be divisible by 4")
    axis_dim = head_dim // 2
    n_freq = head_dim // 4
    perm = np.empty(head_dim, dtype=np.int64)
    for g in range(head_dim):
        axis = g // axis_dim  # 0 = width/columns, 1 = height/rows
        k = g % axis_dim
        freq, half_copy = divmod(k, 2)
        perm[g] = axis * n_freq + freq + half_copy * axis_dim
    return perm


def restore_gguf_qk_to_canonical(
    x: np.ndarray, *, num_heads: int = 16, head_dim: int = 96
) -> np.ndarray:
    """Undo the GGUF converter's per-head Q/K adjacent-pair row permutation."""

    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] != num_heads * head_dim:
        raise ValueError(f"last dimension must be {num_heads * head_dim}, got {x.shape[-1]}")
    local = gguf_vision_qk_local_restore_permutation(head_dim)
    perm = (np.arange(num_heads, dtype=np.int64)[:, None] * head_dim + local[None, :]).reshape(-1)
    out = np.empty_like(x)
    # x[g] is moved to canonical position perm[g].
    out[..., perm] = x
    return out


@dataclass(frozen=True)
class WindowLayout:
    order: np.ndarray  # raster token indexes in window-major order
    inverse: np.ndarray  # inverse permutation, provided for inspection
    segments: tuple[tuple[int, int], ...]  # half-open ranges in window-major order
    window_shapes_hw: tuple[tuple[int, int], ...]


def build_window_layout(patch_height: int, patch_width: int, window_size: int = 32) -> WindowLayout:
    """Group raster patches by spatial 32x32 windows, including ragged edges."""

    gh, gw, ws = int(patch_height), int(patch_width), int(window_size)
    if gh <= 0 or gw <= 0 or ws <= 0:
        raise ValueError("grid and window dimensions must be positive")
    order: list[int] = []
    shapes: list[tuple[int, int]] = []
    segments: list[tuple[int, int]] = []
    start = 0
    for wr in range(0, gh, ws):
        h_here = min(ws, gh - wr)
        for wc in range(0, gw, ws):
            w_here = min(ws, gw - wc)
            for r in range(wr, wr + h_here):
                base = r * gw
                order.extend(range(base + wc, base + wc + w_here))
            length = h_here * w_here
            segments.append((start, start + length))
            shapes.append((h_here, w_here))
            start += length
    order_arr = np.asarray(order, dtype=np.int64)
    if order_arr.size != gh * gw:
        raise AssertionError("window permutation is not complete")
    inverse = np.empty_like(order_arr)
    inverse[order_arr] = np.arange(order_arr.size, dtype=np.int64)
    return WindowLayout(
        order=order_arr,
        inverse=inverse,
        segments=tuple(segments),
        window_shapes_hw=tuple(shapes),
    )


def bidirectional_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    segments: Sequence[tuple[int, int]],
    *,
    scale: float,
    max_score_elements: int = 16_000_000,
) -> np.ndarray:
    """Exact float32 bidirectional attention over contiguous segments.

    Inputs are ``[heads, tokens, head_dim]``.  Each segment is independent;
    the full-image layers use a single segment and the window layers use one
    segment per ragged 32x32 window.  Queries are blocked so that even the
    16k-patch maximum-budget grid does not allocate [heads, N, N] at once.
    """

    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"q/k/v must all be [heads,tokens,dim], got {q.shape}, {k.shape}, {v.shape}")
    heads, tokens, _ = q.shape
    out = np.empty_like(q)
    scale32 = np.float32(scale)
    for seg_start, seg_end in segments:
        seg_len = seg_end - seg_start
        if seg_len <= 0:
            continue
        q_block = max(1, min(seg_len, max(1, max_score_elements // seg_len)))
        for h in range(heads):
            qh = q[h, seg_start:seg_end]
            kh = k[h, seg_start:seg_end]
            vh = v[h, seg_start:seg_end]
            oh = out[h, seg_start:seg_end]
            for q0 in range(0, seg_len, q_block):
                q1 = min(seg_len, q0 + q_block)
                scores = qh[q0:q1] @ kh.T
                scores *= scale32
                scores -= scores.max(axis=1, keepdims=True)
                np.exp(scores, out=scores)
                scores /= scores.sum(axis=1, keepdims=True)
                oh[q0:q1] = scores @ vh
    return out


def pixel_shuffle_dim_major(hidden: np.ndarray, patch_height: int, patch_width: int, merge_size: int = 2) -> np.ndarray:
    """Fold 2x2 patch cells into channels in dim-major (channel-major) order.

    For merged cell o with patches s=0..3 in row-major 2x2 order (top-left,
    top-right, bottom-left, bottom-right), output[:, 4*c + s] =
    hidden[4*o + s, c].  This is the order consumed by mm.0 (6144 columns).
    """

    x = np.asarray(hidden, dtype=np.float32)
    gh, gw, m = int(patch_height), int(patch_width), int(merge_size)
    if x.ndim != 2 or x.shape[0] != gh * gw:
        raise ValueError("hidden must be [patch_height*patch_width, dim]")
    if gh % m or gw % m:
        raise ValueError("patch grid must be divisible by merge_size")
    dim = x.shape[1]
    hm, wm = gh // m, gw // m
    # (H/m, m, W/m, m, D) -> (H/m, W/m, D, m, m); flatten last three dims.
    y = x.reshape(gh, gw, dim).reshape(hm, m, wm, m, dim).transpose(0, 2, 4, 1, 3)
    return np.ascontiguousarray(y).reshape(hm * wm, dim * m * m)


# ---------------------------------------------------------------------------
# Vision tower + projector reference model
# ---------------------------------------------------------------------------


@dataclass
class VisionEmbeddingResult:
    embeddings: np.ndarray  # [num_vision_tokens, 6656], float32, C-contiguous
    layout: dict[str, Any]
    applied_output_norm: bool


class MuseVisionReference:
    """Read-only, streamed-weight NumPy reference for the Muse Glimmer 1.5 mmproj."""

    def __init__(
        self,
        gguf_path: str | os.PathLike[str],
        *,
        config_path: str | os.PathLike[str] | None = None,
        max_image_tokens: int = 4096,
    ):
        self.gguf_path = Path(gguf_path)
        self.spec = load_vision_spec(config_path)
        validate_supported_spec(self.spec)
        if int(max_image_tokens) <= 0:
            raise ValueError("max_image_tokens must be positive")
        self.max_image_tokens = int(max_image_tokens)
        self.reader = MMProjGGUF(gguf_path)
        try:
            _validate_mmproj(self.reader, self.spec)
            self.image_mean = tuple(float(x) for x in self.reader.metadata["clip.vision.image_mean"])
            self.image_std = tuple(float(x) for x in self.reader.metadata["clip.vision.image_std"])
            h = self.spec.hidden_size
            p = self.spec.patch_size
            # The GGUF stores the two temporal slices of the patch embedding as
            # separate F32 [P, P, C, H] tensors.  A static still is identical in
            # both temporal slots, so its embedding uses the sum of the slices.
            w0 = self.reader.get_tensor("v.patch_embd.weight").reshape(h, 3 * p * p)
            w1 = self.reader.get_tensor("v.patch_embd.weight.1").reshape(h, 3 * p * p)
            self._patch_embedding_weight = np.ascontiguousarray(w0 + w1, dtype=np.float32)
            del w0, w1
            self._position_table = np.ascontiguousarray(
                self.reader.get_tensor("v.position_embd.weight").reshape(
                    self.spec.pos_emb_height, self.spec.pos_emb_width, h
                ),
                dtype=np.float32,
            )
            self._pre_ln_weight = self.reader.get_tensor("v.pre_ln.weight")
            self._pre_ln_bias = self.reader.get_tensor("v.pre_ln.bias")
            self._post_ln_weight = self.reader.get_tensor("v.post_ln.weight")
            self._post_ln_bias = self.reader.get_tensor("v.post_ln.bias")
        except Exception:
            self.reader.close()
            raise

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "MuseVisionReference":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - destructor timing is GC-dependent
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
        # GGML row-major dequantization in reversed dims gives weight [out, in].
        y = x @ weight.T
        if bias is not None:
            y += bias
        return np.asarray(y, dtype=np.float32)

    def _embed_patches(self, patch_rows: np.ndarray) -> np.ndarray:
        """Embed raster patch rows [N, 1176] into [N, 1536] float32."""

        expected_cols = self.spec.patch_temporal * 3 * self.spec.patch_size * self.spec.patch_size
        if patch_rows.ndim != 2 or patch_rows.shape[1] != expected_cols:
            raise ValueError(f"patch_rows must be [N, {expected_cols}], got {patch_rows.shape}")
        if not np.array_equal(patch_rows[:, : expected_cols // 2], patch_rows[:, expected_cols // 2 :]):
            raise ValueError("this static-image reference expects identical temporal patch slots")
        # Static-image fast path: both temporal slices read the same pixels.
        return self._linear(
            np.ascontiguousarray(patch_rows[:, : expected_cols // 2], dtype=np.float32),
            self._patch_embedding_weight,
        )

    def _position_embeddings(self, plan: ImagePlan) -> np.ndarray:
        return interpolate_position_embeddings(
            self._position_table,
            plan.patch_height,
            plan.patch_width,
            pos_emb_height=self.spec.pos_emb_height,
            pos_emb_width=self.spec.pos_emb_width,
        )

    def _block(
        self,
        x: np.ndarray,
        layer_idx: int,
        cos: np.ndarray,
        sin: np.ndarray,
        window_layout: WindowLayout,
    ) -> np.ndarray:
        pre = f"v.blk.{layer_idx}."
        r = self.reader
        n = x.shape[0]
        heads = self.spec.num_attention_heads
        head_dim = self.spec.head_dim
        layer_type = self.spec.layer_types[layer_idx]

        # Pre-norm self-attention.
        h = layer_norm(x, r.get_tensor(pre + "ln1.weight"), r.get_tensor(pre + "ln1.bias"), self.spec.layer_norm_eps)
        q = self._linear(h, r.get_tensor(pre + "attn_q.weight"), r.get_tensor(pre + "attn_q.bias"))
        k = self._linear(h, r.get_tensor(pre + "attn_k.weight"), r.get_tensor(pre + "attn_k.bias"))
        v = self._linear(h, r.get_tensor(pre + "attn_v.weight"), r.get_tensor(pre + "attn_v.bias"))
        del h
        # The GGUF converter stores Q/K (including their biases) pair-interleaved
        # per head for its adjacent-pair RoPE kernel.  Restore the canonical
        # [w first halves | h first halves | w second halves | h second halves]
        # layout before applying our half-split axial RoPE.  V and attn_out are
        # not permuted in this GGUF.
        q = restore_gguf_qk_to_canonical(q, num_heads=heads, head_dim=head_dim)
        k = restore_gguf_qk_to_canonical(k, num_heads=heads, head_dim=head_dim)
        q = q.reshape(n, heads, head_dim).transpose(1, 0, 2)
        k = k.reshape(n, heads, head_dim).transpose(1, 0, 2)
        v = np.ascontiguousarray(v.reshape(n, heads, head_dim).transpose(1, 0, 2))
        q = apply_axial_rope(q, cos, sin)
        k = apply_axial_rope(k, cos, sin)

        if layer_type == "window_attention":
            order = window_layout.order
            q = np.ascontiguousarray(q[:, order, :])
            k = np.ascontiguousarray(k[:, order, :])
            v = np.ascontiguousarray(v[:, order, :])
            segments = window_layout.segments
        else:
            segments = ((0, n),)
        attn = bidirectional_attention(q, k, v, segments, scale=1.0 / math.sqrt(head_dim))
        del q, k, v
        attn = attn.transpose(1, 0, 2).reshape(n, heads * head_dim)
        if layer_type == "window_attention":
            restored = np.empty_like(attn)
            restored[window_layout.order] = attn
            attn = restored
        attn = self._linear(attn, r.get_tensor(pre + "attn_out.weight"), r.get_tensor(pre + "attn_out.bias"))
        x = x + attn
        del attn

        # Pre-norm exact-GELU MLP.
        h = layer_norm(x, r.get_tensor(pre + "ln2.weight"), r.get_tensor(pre + "ln2.bias"), self.spec.layer_norm_eps)
        h = self._linear(h, r.get_tensor(pre + "ffn_up.weight"), r.get_tensor(pre + "ffn_up.bias"))
        h = gelu_exact(h)
        h = self._linear(h, r.get_tensor(pre + "ffn_down.weight"), r.get_tensor(pre + "ffn_down.bias"))
        x = x + h
        return np.asarray(x, dtype=np.float32)

    def _project(self, merged: np.ndarray, *, apply_output_norm: bool) -> np.ndarray:
        expected_dim = self.spec.hidden_size * self.spec.merge_size * self.spec.merge_size
        if merged.ndim != 2 or merged.shape[1] != expected_dim:
            raise ValueError(f"merged patches must be [N, {expected_dim}], got {merged.shape}")
        r = self.reader
        h = self._linear(merged, r.get_tensor("mm.0.weight"))
        h = gelu_exact(h)
        h = self._linear(h, r.get_tensor("mm.1.weight"))
        h = gelu_exact(h)
        out = self._linear(h, r.get_tensor("mm.2.weight"))
        if apply_output_norm:
            # MuseGlimmerRMSNorm(with_scale=False, eps=text_config.rms_norm_eps).
            out = rms_norm_no_weight(out, self.spec.rms_norm_eps)
        return np.ascontiguousarray(out, dtype=np.float32)

    def encode_image(
        self,
        image: Image.Image | str | os.PathLike[str],
        *,
        max_image_tokens: int | None = None,
        apply_output_norm: bool = True,
    ) -> VisionEmbeddingResult:
        """Encode one static image into ``[num_vision_tokens, 6656]`` float32.

        Args:
            image: RGB (or convertible) PIL image, or a path accepted by Pillow.
            max_image_tokens: cap in merged tokens; defaults to the value passed
                to the constructor (4096).
            apply_output_norm: apply the official weightless RMSNorm after
                mm.2.  Default True gives embeddings ready to scatter into the
                text model.  False returns the raw mm.2 projection.

        Returns:
            VisionEmbeddingResult with ``embeddings``, ``layout`` and
            ``applied_output_norm``.
        """

        cap = self.max_image_tokens if max_image_tokens is None else int(max_image_tokens)
        if cap <= 0:
            raise ValueError("max_image_tokens must be positive")
        rgb = _as_rgb_image(image)
        plan = plan_image(
            rgb.height,
            rgb.width,
            max_image_tokens=cap,
            patch_size=self.spec.patch_size,
            merge_size=self.spec.merge_size,
        )
        patch_rows = _patchify_rgb(
            rgb,
            plan,
            patch_size=self.spec.patch_size,
            temporal_patch_size=self.spec.patch_temporal,
            image_mean=self.image_mean,
            image_std=self.image_std,
        )
        x = self._embed_patches(patch_rows)
        x += self._position_embeddings(plan)
        x = layer_norm(x, self._pre_ln_weight, self._pre_ln_bias, self.spec.layer_norm_eps)

        cos, sin = vision_rope_cos_sin(
            plan.patch_height,
            plan.patch_width,
            head_dim=self.spec.head_dim,
            theta=self.spec.rope_theta,
        )
        window_layout = build_window_layout(plan.patch_height, plan.patch_width, self.spec.window_size)
        for layer_idx in range(self.spec.num_hidden_layers):
            x = self._block(x, layer_idx, cos, sin, window_layout)
        x = layer_norm(x, self._post_ln_weight, self._post_ln_bias, self.spec.layer_norm_eps)

        merged = pixel_shuffle_dim_major(
            x, plan.patch_height, plan.patch_width, merge_size=self.spec.merge_size
        )
        embeddings = self._project(merged, apply_output_norm=apply_output_norm)
        layout = plan.to_layout_dict(
            output_dim=self.spec.text_hidden_size,
            patch_size=self.spec.patch_size,
            merge_size=self.spec.merge_size,
            temporal_patch_size=self.spec.patch_temporal,
            window_size=self.spec.window_size,
            applied_output_norm=apply_output_norm,
        )
        layout["projector_hidden_size"] = self.spec.projector_hidden_size
        layout["projector_hidden_act"] = self.spec.projector_hidden_act
        layout["final_rmsnorm_eps"] = self.spec.rms_norm_eps if apply_output_norm else None
        if embeddings.shape != (plan.num_tokens, self.spec.text_hidden_size):
            raise AssertionError(
                f"unexpected output shape {embeddings.shape}, wanted {(plan.num_tokens, self.spec.text_hidden_size)}"
            )
        if embeddings.dtype != np.float32:
            raise AssertionError(f"unexpected output dtype {embeddings.dtype}")
        return VisionEmbeddingResult(embeddings=embeddings, layout=layout, applied_output_norm=apply_output_norm)


def encode_image(
    gguf_path: str | os.PathLike[str],
    image: Image.Image | str | os.PathLike[str],
    *,
    config_path: str | os.PathLike[str] | None = None,
    max_image_tokens: int = 4096,
    apply_output_norm: bool = True,
) -> VisionEmbeddingResult:
    """One-shot convenience API: load, encode one image, and close the GGUF."""

    with MuseVisionReference(gguf_path, config_path=config_path, max_image_tokens=max_image_tokens) as model:
        return model.encode_image(image, apply_output_norm=apply_output_norm)


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------


def _summarize_result(result: VisionEmbeddingResult, elapsed: float) -> dict[str, Any]:
    e = result.embeddings
    row_rms = np.sqrt(np.mean(e * e, axis=1, dtype=np.float32))
    return {
        "shape": list(e.shape),
        "dtype": str(e.dtype),
        "c_contiguous": bool(e.flags.c_contiguous),
        "all_finite": bool(np.isfinite(e).all()),
        "min": float(e.min()),
        "max": float(e.max()),
        "mean": float(e.mean(dtype=np.float64)),
        "std": float(e.std(dtype=np.float64)),
        "row_rms_min": float(row_rms.min()),
        "row_rms_mean": float(row_rms.mean()),
        "row_rms_max": float(row_rms.max()),
        "elapsed_seconds": round(float(elapsed), 4),
        "layout": result.layout,
    }


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, help="path to mmproj-7b7ccaf0d057.gguf")
    parser.add_argument("--image", required=True, help="input static image path")
    parser.add_argument("--config", default=None, help="optional official config.json")
    parser.add_argument("--max-image-tokens", type=int, default=4096)
    parser.add_argument("--raw-projection", action="store_true", help="skip the final weightless RMSNorm")
    parser.add_argument("--out", default=None, help="optional .npy output path for embeddings")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    with MuseVisionReference(
        args.gguf, config_path=args.config, max_image_tokens=args.max_image_tokens
    ) as model:
        result = model.encode_image(args.image, apply_output_norm=not args.raw_projection)
    elapsed = time.perf_counter() - t0
    summary = _summarize_result(result, elapsed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, result.embeddings)
        print(f"saved embeddings to {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
