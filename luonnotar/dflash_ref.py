"""Experimental NumPy reference for the Muse Glimmer 1.5 DFlash-2 drafter.

This module is intentionally standalone and independent of Luonnotar's runtime.
It reads the Q4_K / BF16 / F32 tensors directly from the GGUF container and
implements the DFlash-2 mathematics in readable float32 NumPy.  It is a
correctness/reference component, not a fast production sampler.

The draft file contains no token embedding and no target LM head.  Callers
must supply those through callbacks (or direct embedding vectors) to
``MuseDFlashDraft.propose``.  The target verifier remains the output authority.
See ``experiments/dflash-ref-notes.md`` for the derivation, assumptions and
the evidence collected against the release weights.
"""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ggml type codes from ggml.h.  The names in the sidecar .tensors.json are
# deliberately not used: that sidecar labels Q4_K as "Q6_K" and BF16 as
# "Q4_0_4_8".
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

# code -> (short name, elements per block, bytes per block)
GGML_TYPE_LAYOUT: dict[int, tuple[str, int, int]] = {
    GGML_TYPE_F32: ("F32", 1, 4),
    GGML_TYPE_F16: ("F16", 1, 2),
    GGML_TYPE_Q4_0: ("Q4_0", 32, 18),
    GGML_TYPE_Q4_1: ("Q4_1", 32, 20),
    GGML_TYPE_Q8_0: ("Q8_0", 32, 34),
    GGML_TYPE_Q4_K: ("Q4_K", 256, 144),
    GGML_TYPE_Q6_K: ("Q6_K", 256, 210),
    GGML_TYPE_BF16: ("BF16", 1, 2),
}

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# Target-side head constants read from the sibling Muse Glimmer 1.5 target
# GGUF metadata (not present in the draft file):
#   muse-glimmer.logit_scale = 0.1961161345243454
#   muse-glimmer.final_logit_softcapping = 20.0
# They are exported as convenience constants only; this module never silently
# applies them unless the caller enables the transformation.
MUSE_GLIMMER_1_5_TARGET_LOGIT_SCALE = 0.1961161345243454
MUSE_GLIMMER_1_5_TARGET_LOGIT_SOFTCAP = 20.0


class GGUFError(ValueError):
    """Raised for a malformed or unsupported GGUF file."""


class UnsupportedGGMLTypeError(GGUFError):
    """Raised when a tensor uses a type outside the documented supported set."""


class _UnsetType:
    def __repr__(self) -> str:
        return "<use-constructor-default>"


_UNSET: Any = _UnsetType()


# ---------------------------------------------------------------------------
# Dense and quantized block conversion
# ---------------------------------------------------------------------------


def bf16_to_float32(words: np.ndarray) -> np.ndarray:
    """Widen raw BF16 bit patterns to float32 (exact, no arithmetic)."""

    w = np.ascontiguousarray(words, dtype="<u2")
    widened = w.astype(np.uint32) << np.uint32(16)
    return widened.view(np.float32).copy()


def round_to_bf16(values: np.ndarray) -> np.ndarray:
    """Round float32 values to BF16 (round-to-nearest, ties-to-even).

    Returns float32 carrying values exactly representable in BF16.  NaNs are
    not used by the drafter; finite inputs follow IEEE round-to-nearest-even.
    """

    f = np.ascontiguousarray(values, dtype="<f4")
    bits = f.view("<u4")
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    out = (rounded & np.uint32(0xFFFF0000)).view("<f4")
    return np.array(out, dtype=np.float32, copy=True)


def postprocess_unary_logits(
    raw_logits: np.ndarray,
    *,
    scale: float = 1.0,
    softcap: float | None = None,
) -> np.ndarray:
    """Optionally turn raw target-head logits into DFlash-2 unary scores.

    Muse Glimmer 1.5's target head is documented as
    ``logits = 20 * tanh((hidden @ output.weight.T * logit_scale) / 20)``
    with ``logit_scale = 0.1961161345243454``.  DFlash-2's selector documents
    its unary inputs as target-head scores; whether a particular runtime
    treats those as raw or final logits is kept explicit here:

    * ``scale=1.0, softcap=None`` (default): use callback output verbatim.
    * ``scale=target.logit_scale, softcap=target.final_logit_softcapping``:
      apply the target's final multiply-then-softcap to raw logits.

    The transformation is elementwise and float32.  It never changes token
    ranking in the top-k list when scale is positive; it can change relative
    weights between unary scores and selector interaction terms.
    """

    x = np.asarray(raw_logits, dtype=np.float32)
    if not math.isfinite(float(scale)):
        raise ValueError(f"unary logit scale must be finite, got {scale}")
    y = x if float(scale) == 1.0 else (x * np.float32(scale)).astype(np.float32, copy=False)
    if softcap is not None:
        cap = float(softcap)
        if not math.isfinite(cap) or cap <= 0.0:
            raise ValueError(f"unary softcap must be finite and positive, got {softcap}")
        y = (np.float32(cap) * np.tanh(y / np.float32(cap))).astype(np.float32, copy=False)
    return np.asarray(y, dtype=np.float32)


def unpack_q4_k_scales(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the twelve Q4_K scale bytes into eight (scale, min) pairs.

    The bit layout is the K-quant packing documented for block_q4_K:
      * j=0..3: ds[j] = s[j] & 63, ms[j] = s[j+4] & 63
      * j=4..7: low nibble of s[8+k] gives the low four scale bits, bits
        6..7 of s[k] give the top two; the min uses the high nibble of
        s[8+k] and bits 6..7 of s[4+k].

    Parameters
    ----------
    scales:
        uint8 array whose last axis is the 12-byte ``scales`` field.

    Returns
    -------
    (ds, ms)
        Two uint8 arrays with shape ``scales.shape[:-1] + (8,)``.
    """

    s = np.asarray(scales, dtype=np.uint8)
    if s.shape[-1] != 12:
        raise ValueError(f"Q4_K scales field must have 12 bytes, got {s.shape[-1]}")
    prefix = s.shape[:-1]
    ds = np.empty(prefix + (8,), dtype=np.uint8)
    ms = np.empty(prefix + (8,), dtype=np.uint8)
    ds[..., 0:4] = s[..., 0:4] & np.uint8(0x3F)
    ms[..., 0:4] = s[..., 4:8] & np.uint8(0x3F)
    ds[..., 4:8] = (s[..., 8:12] & np.uint8(0x0F)) | (
        (s[..., 0:4] >> np.uint8(2)) & np.uint8(0x30)
    )
    ms[..., 4:8] = (s[..., 8:12] >> np.uint8(4)) | (
        (s[..., 4:8] >> np.uint8(2)) & np.uint8(0x30)
    )
    return ds, ms


def _q4_k_blocks_to_float32(blocks: np.ndarray) -> np.ndarray:
    """Dequantize an owned [nblocks, 144] uint8 array into [nblocks, 256]."""

    n = blocks.shape[0]
    out = np.empty((n, 256), dtype=np.float32)
    if n == 0:
        return out

    # d and dmin are the two leading IEEE fp16 words of each super-block.
    dm = blocks[:, 0:4].copy().view("<f2").reshape(n, 2).astype(np.float32)
    d = dm[:, 0:1]
    dmin = dm[:, 1:2]
    ds, ms = unpack_q4_k_scales(blocks[:, 4:16])
    ds_f = ds.astype(np.float32)
    ms_f = ms.astype(np.float32)

    # Each 32-byte qs chunk covers 64 output values: low nibbles are the
    # first 32 values, high nibbles the next 32.  Eight consecutive such
    # groups of 32 are the eight sub-blocks addressed by ds/ms.
    dst = out.reshape(n, 8, 32)
    qb = blocks[:, 16:144].reshape(n, 4, 32)
    dst[:, 0::2, :] = qb & np.uint8(0x0F)
    dst[:, 1::2, :] = qb >> np.uint8(4)
    dst *= (d * ds_f)[:, :, None]
    dst += (-(dmin * ms_f))[:, :, None]
    return out


def dequantize_q4_k(raw: np.ndarray, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Dequantize raw Q4_K bytes to float32.

    One 144-byte Q4_K super-block encodes 256 weights as
    ``(d * ds[j]) * q - (dmin * ms[j])`` with eight 6-bit sub-block pairs.
    The implementation does not assume the eight pairs are equal.
    """

    arr = np.asarray(raw, dtype=np.uint8)
    if arr.ndim == 1:
        if arr.size % 144 != 0:
            raise ValueError(f"Q4_K byte count {arr.size} is not a multiple of 144")
        blocks = arr.reshape(-1, 144)
    elif arr.ndim == 2 and arr.shape[1] == 144:
        blocks = arr
    else:
        raise ValueError(f"Q4_K input must be bytes or [n,144], got {arr.shape}")

    nblocks = blocks.shape[0]
    flat = np.empty((nblocks, 256), dtype=np.float32)
    chunk_blocks = 32768
    for start in range(0, nblocks, chunk_blocks):
        end = min(start + chunk_blocks, nblocks)
        chunk = np.array(blocks[start:end], dtype=np.uint8, order="C", copy=True)
        flat[start:end] = _q4_k_blocks_to_float32(chunk)
    if shape is not None:
        if math.prod(shape) != nblocks * 256:
            raise ValueError(f"cannot reshape {nblocks * 256} values to {shape}")
        return flat.reshape(shape)
    return flat.reshape(-1)


def _q4_0_blocks_to_float32(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d = blocks[:, 0:2].copy().view("<f2").reshape(n, 1).astype(np.float32)
    q = blocks[:, 2:18]
    lo = (q & np.uint8(0x0F)).astype(np.float32) - np.float32(8.0)
    hi = (q >> np.uint8(4)).astype(np.float32) - np.float32(8.0)
    return (np.concatenate((lo, hi), axis=1) * d).astype(np.float32, copy=False)


def _q4_1_blocks_to_float32(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    dm = blocks[:, 0:4].copy().view("<f2").reshape(n, 2).astype(np.float32)
    d = dm[:, 0:1]
    m = dm[:, 1:2]
    q = blocks[:, 4:20]
    lo = (q & np.uint8(0x0F)).astype(np.float32)
    hi = (q >> np.uint8(4)).astype(np.float32)
    qv = np.concatenate((lo, hi), axis=1)
    return (qv * d + m).astype(np.float32, copy=False)


def _q8_0_blocks_to_float32(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    d = blocks[:, 0:2].copy().view("<f2").reshape(n, 1).astype(np.float32)
    q = blocks[:, 2:34].copy().view("<i1").reshape(n, 32)
    return (q.astype(np.float32) * d).astype(np.float32, copy=False)


def _q6_k_blocks_to_float32(blocks: np.ndarray) -> np.ndarray:
    """Decode the documented Q6_K layout (enabled for completeness).

    The release Muse Glimmer 1.5 draft contains no Q6_K tensors; this path is
    covered only by a synthetic self-check in the experimental tests.
    """

    n = blocks.shape[0]
    ql = blocks[:, 0:128].reshape(n, 2, 64)
    qh = blocks[:, 128:192].reshape(n, 2, 32)
    sc = blocks[:, 192:208].copy().view("<i1").reshape(n, 2, 8)
    d = blocks[:, 208:210].copy().view("<f2").reshape(n, 1, 1, 1).astype(np.float32)
    out = np.empty((n, 2, 4, 32), dtype=np.float32)
    q_lo0 = ql[:, :, 0:32] & np.uint8(0x0F)
    q_lo1 = ql[:, :, 32:64] & np.uint8(0x0F)
    q_hi0 = ql[:, :, 0:32] >> np.uint8(4)
    q_hi1 = ql[:, :, 32:64] >> np.uint8(4)
    # Quarter order q1..q4 within each 128-value half.
    parts = (
        (q_lo0, 0),  # q1: ql low nibble 0..31, qh bits 0..1, scales 0,1
        (q_lo1, 2),  # q2: ql low nibble 32..63, qh bits 2..3, scales 2,3
        (q_hi0, 4),  # q3: ql high nibble 0..31, qh bits 4..5, scales 4,5
        (q_hi1, 6),  # q4: ql high nibble 32..63, qh bits 6..7, scales 6,7
    )
    for qi, (nibbles, shift) in enumerate(parts):
        high = ((qh >> np.uint8(shift)) & np.uint8(0x03)) << np.uint8(4)
        qv = (nibbles | high).astype(np.float32) - np.float32(32.0)
        sf = sc[:, :, shift : shift + 2].astype(np.float32)  # [n, 2 halves, 2 scale rows]
        sf = sf[:, :, :, None]
        out[:, :, qi, :] = (qv.reshape(n, 2, 2, 16) * sf).reshape(n, 2, 32)
    out *= d
    return out.reshape(n, 256)


def dequantize_raw(
    raw: Any, type_code: int, shape: tuple[int, ...]
) -> np.ndarray:
    """Convert raw little-endian tensor bytes of any supported type to float32."""

    if type_code not in GGML_TYPE_LAYOUT:
        raise UnsupportedGGMLTypeError(f"unsupported ggml type code {type_code}")
    name, block_elems, block_bytes = GGML_TYPE_LAYOUT[type_code]
    count = math.prod(shape)
    if count % block_elems != 0:
        raise GGUFError(
            f"tensor with shape {shape} is not a multiple of {name} block size {block_elems}"
        )
    expected = (count // block_elems) * block_bytes
    if len(raw) != expected:
        raise GGUFError(f"raw byte size {len(raw)} does not match {name} size {expected}")
    if type_code == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4", count=count).astype(np.float32, copy=True).reshape(shape)
    if type_code == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2", count=count).astype(np.float32).reshape(shape)
    if type_code == GGML_TYPE_BF16:
        words = np.frombuffer(raw, dtype="<u2", count=count)
        return bf16_to_float32(words).reshape(shape)
    if type_code == GGML_TYPE_Q4_K:
        return dequantize_q4_k(raw, shape=shape)

    if type_code == GGML_TYPE_Q4_0:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        flat = _q4_0_blocks_to_float32(blocks)
    elif type_code == GGML_TYPE_Q4_1:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
        flat = _q4_1_blocks_to_float32(blocks)
    elif type_code == GGML_TYPE_Q8_0:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        flat = _q8_0_blocks_to_float32(blocks)
    elif type_code == GGML_TYPE_Q6_K:
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
        flat = _q6_k_blocks_to_float32(blocks)
    else:  # pragma: no cover - guarded by GGML_TYPE_LAYOUT above
        raise UnsupportedGGMLTypeError(f"unsupported ggml type code {type_code}")
    return flat.reshape(shape)


# ---------------------------------------------------------------------------
# Minimal read-only GGUF v2/v3 container reader
# ---------------------------------------------------------------------------


_GGUF_SCALAR_FORMATS: dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_KEEP_KEYS = {
    "general.architecture",
    "general.alignment",
    "general.name",
    "tokenizer.ggml.mask_token_id",
}
_GGUF_KEEP_PREFIXES = ("dflash.", "muse-glimmer.")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]  # GGUF ne order: ne[0] is contiguous (fastest)
    type_code: int
    offset: int  # relative to the aligned tensor-data start
    nbytes: int
    abs_offset: int

    @property
    def type_name(self) -> str:
        return GGML_TYPE_LAYOUT.get(self.type_code, (f"type_{self.type_code}",))[0]

    @property
    def numel(self) -> int:
        return math.prod(self.dims)


class GGUFReader:
    """Read GGUF metadata/directory and expose raw tensor views.

    Only the small metadata needed by the drafter is retained.  Large
    tokenizer arrays are skipped without materialization.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self.file_size = os.path.getsize(self.path)
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self.version = 0
        self.tensor_count = 0
        self.metadata_count = 0
        self.alignment = GGUF_DEFAULT_ALIGNMENT
        self.data_offset = 0
        self._parse()

    def _parse(self) -> None:
        buf = bytearray()
        pos = 0
        with open(self.path, "rb") as fh:
            def ensure(end: int) -> None:
                nonlocal buf
                while len(buf) < end:
                    want = max(end - len(buf), 1 << 20)
                    chunk = fh.read(want)
                    if not chunk:
                        raise GGUFError(
                            f"truncated GGUF at offset {len(buf)} (needed {end})"
                        )
                    buf.extend(chunk)

            def u(fmt: str, size: int) -> Any:
                nonlocal pos
                ensure(pos + size)
                val = struct.unpack_from(fmt, buf, pos)[0]
                pos += size
                return val

            def read_string() -> str:
                nonlocal pos
                n = u("<Q", 8)
                ensure(pos + n)
                raw = bytes(buf[pos : pos + n])
                pos += n
                try:
                    return raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise GGUFError("invalid UTF-8 string in GGUF") from exc

            def skip_string() -> None:
                nonlocal pos
                ensure(pos + 8)
                n = struct.unpack_from("<Q", buf, pos)[0]
                pos += 8
                ensure(pos + n)
                pos += n

            def skip_array(elem_type: int, count: int) -> None:
                nonlocal pos
                if elem_type in _GGUF_SCALAR_FORMATS:
                    size = struct.calcsize(_GGUF_SCALAR_FORMATS[elem_type])
                    ensure(pos + count * size)
                    pos += count * size
                elif elem_type == _GGUF_TYPE_STRING:
                    for _ in range(count):
                        skip_string()
                else:
                    raise GGUFError(f"unsupported GGUF array element type {elem_type}")

            def read_value(typ: int) -> Any:
                nonlocal pos
                if typ in _GGUF_SCALAR_FORMATS:
                    fmt = _GGUF_SCALAR_FORMATS[typ]
                    return u(fmt, struct.calcsize(fmt))
                if typ == _GGUF_TYPE_STRING:
                    return read_string()
                if typ == _GGUF_TYPE_ARRAY:
                    elem_type = u("<I", 4)
                    count = u("<Q", 8)
                    if elem_type in _GGUF_SCALAR_FORMATS:
                        fmt = _GGUF_SCALAR_FORMATS[elem_type]
                        size = struct.calcsize(fmt)
                        ensure(pos + count * size)
                        vals = list(struct.unpack_from("<" + fmt[1:] * count, buf, pos))
                        pos += count * size
                        return vals
                    if elem_type == _GGUF_TYPE_STRING:
                        return [read_string() for _ in range(count)]
                    raise GGUFError(f"unsupported GGUF metadata array type {elem_type}")
                raise GGUFError(f"unsupported GGUF metadata value type {typ}")

            ensure(24)
            magic = bytes(buf[0:4])
            if magic != GGUF_MAGIC:
                raise GGUFError(f"not a GGUF file: magic={magic!r}")
            pos = 4
            self.version = u("<I", 4)
            if self.version not in (2, 3):
                raise GGUFError(f"unsupported GGUF version {self.version}")
            self.tensor_count = u("<Q", 8)
            self.metadata_count = u("<Q", 8)

            for _ in range(self.metadata_count):
                key = read_string()
                vtype = u("<I", 4)
                keep = key in _GGUF_KEEP_KEYS or key.startswith(_GGUF_KEEP_PREFIXES)
                if keep:
                    self.metadata[key] = read_value(vtype)
                else:
                    if vtype in _GGUF_SCALAR_FORMATS:
                        fmt = _GGUF_SCALAR_FORMATS[vtype]
                        ensure(pos + struct.calcsize(fmt))
                        pos += struct.calcsize(fmt)
                    elif vtype == _GGUF_TYPE_STRING:
                        skip_string()
                    elif vtype == _GGUF_TYPE_ARRAY:
                        elem_type = u("<I", 4)
                        count = u("<Q", 8)
                        skip_array(elem_type, count)
                    else:
                        raise GGUFError(f"unsupported GGUF metadata value type {vtype}")

            raw_infos: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(self.tensor_count):
                name = read_string()
                ndim = u("<I", 4)
                if ndim > 8:
                    raise GGUFError(f"implausible tensor rank {ndim} for {name}")
                dims = tuple(int(u("<Q", 8)) for _ in range(ndim))
                type_code = int(u("<I", 4))
                rel_offset = int(u("<Q", 8))
                raw_infos.append((name, dims, type_code, rel_offset))

        self.alignment = int(self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if self.alignment <= 0 or self.alignment & (self.alignment - 1):
            raise GGUFError(f"invalid GGUF alignment {self.alignment}")
        self.data_offset = (pos + self.alignment - 1) // self.alignment * self.alignment
        if self.data_offset > self.file_size:
            raise GGUFError("GGUF tensor directory ends beyond end of file")

        for name, dims, type_code, rel_offset in raw_infos:
            if name in self.tensors:
                raise GGUFError(f"duplicate tensor name {name!r}")
            if name == "" or len(name) > 64:
                raise GGUFError(f"invalid tensor name {name!r}")
            if type_code not in GGML_TYPE_LAYOUT:
                raise UnsupportedGGMLTypeError(
                    f"tensor {name!r} has unsupported ggml type code {type_code}"
                )
            if any(d <= 0 for d in dims):
                raise GGUFError(f"tensor {name!r} has non-positive dimension {dims}")
            _, block_elems, block_bytes = GGML_TYPE_LAYOUT[type_code]
            numel = math.prod(dims)
            if numel % block_elems != 0:
                raise GGUFError(
                    f"tensor {name!r} shape {dims} incompatible with {GGML_TYPE_LAYOUT[type_code][0]}"
                )
            nbytes = (numel // block_elems) * block_bytes
            abs_offset = self.data_offset + rel_offset
            if abs_offset + nbytes > self.file_size:
                raise GGUFError(
                    f"tensor {name!r} exceeds file size "
                    f"(requires {abs_offset + nbytes}, file is {self.file_size} bytes)"
                )
            self.tensors[name] = TensorInfo(
                name=name,
                dims=dims,
                type_code=type_code,
                offset=rel_offset,
                nbytes=nbytes,
                abs_offset=abs_offset,
            )

    def raw_view(self, name: str) -> np.ndarray:
        """Return a read-only uint8 memmap over the tensor payload."""

        try:
            info = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"tensor {name!r} not in GGUF") from exc
        return np.memmap(
            self.path,
            dtype=np.uint8,
            mode="r",
            offset=info.abs_offset,
            shape=(info.nbytes,),
        )

    def load_tensor(self, name: str) -> np.ndarray:
        """Load/dequantize a tensor to float32 in logical PyTorch-like order.

        GGUF dims are ne[0..n-1] with ne[0] contiguous.  Linear weights have
        dims [in_features, out_features], so the returned matrix has shape
        [out_features, in_features], ready for ``x @ W.T``.
        """

        info = self.tensors[name]
        shape = tuple(reversed(info.dims))
        return dequantize_raw(self.raw_view(name), info.type_code, shape)


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 8 << 20) -> str:
    """Streaming SHA-256 helper used by the self-check harness."""

    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Elementary model math
# ---------------------------------------------------------------------------


def plain_rmsnorm(
    x: np.ndarray, weight: np.ndarray | None = None, eps: float = 1e-5
) -> np.ndarray:
    """``weight * x / sqrt(mean(x^2) + eps)`` over the last axis, float32."""

    xf = np.asarray(x, dtype=np.float32)
    mean_sq = np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32)
    inv_rms = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))
    y = xf * inv_rms
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float32)
    return y.astype(np.float32, copy=False)


def apply_rope_split_half(
    x: np.ndarray,
    positions: np.ndarray | int,
    theta: float,
    *,
    inv_freq: np.ndarray | None = None,
) -> np.ndarray:
    """Apply full-head split-half RoPE at absolute scalar ``positions``.

    Pairs are ``(d, d + head_dim/2)``.  Frequencies and angles are computed in
    float64 and the resulting cos/sin are rounded to float32 before rotating
    the float32 activations.
    """

    xf = np.asarray(x, dtype=np.float32)
    head_dim = xf.shape[-1]
    half = head_dim // 2
    if head_dim % 2:
        raise ValueError(f"RoPE head dimension must be even, got {head_dim}")
    if inv_freq is None:
        freq = np.power(
            np.float64(theta),
            -2.0 * np.arange(half, dtype=np.float64) / float(head_dim),
        )
    else:
        freq = np.asarray(inv_freq, dtype=np.float64)
        if freq.shape != (half,):
            raise ValueError(f"inv_freq must have shape ({half},), got {freq.shape}")
    pos = np.asarray(positions, dtype=np.float64)
    while pos.ndim < xf.ndim - 1:
        pos = pos[..., None]
    angles = pos[..., None] * freq
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    return np.concatenate((x1 * cos - x2 * sin, x2 * cos + x1 * sin), axis=-1).astype(
        np.float32, copy=False
    )


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU in float32 using the tanh identity for overflow safety."""

    xf = np.asarray(x, dtype=np.float32)
    half = np.float32(0.5)
    return (xf * (half * (np.float32(1.0) + np.tanh(half * xf)))).astype(
        np.float32, copy=False
    )


def dynamic_grouped_conv_side(
    x: np.ndarray,
    base_side: np.ndarray,
    delta_side: np.ndarray,
    group_size: int,
) -> np.ndarray:
    """Apply one side (input or output) of the two-tap grouped convolution.

    ``x`` has shape [W,H]; ``base_side`` has shape [2,H] (tap, channel);
    ``delta_side`` has shape [W,2,H/group_size].  For row i, group g,
    intra-group channel j::

        y[i,g,j] = (base[0,g,j] + delta[i,0,g]) * x[i,g,j]
                 + (i > 0) * (base[1,g,j] + delta[i,1,g]) * x[i-1,g,j]

    A delta is shared by all channels in a group; base coefficients vary by
    channel.  The convolution has no state outside this W-row block.
    """

    xf = np.asarray(x, dtype=np.float32)
    base = np.asarray(base_side, dtype=np.float32)
    delta = np.asarray(delta_side, dtype=np.float32)
    if xf.ndim != 2:
        raise ValueError(f"convolution input must be [W,H], got {xf.shape}")
    w, h = xf.shape
    if group_size <= 0 or h % group_size != 0:
        raise ValueError(f"H={h} is not divisible by conv group size {group_size}")
    groups = h // group_size
    if base.shape != (2, h):
        raise ValueError(f"base_side must be [2,{h}], got {base.shape}")
    if delta.shape != (w, 2, groups):
        raise ValueError(
            f"delta_side must be [{w},2,{groups}], got {delta.shape}"
        )
    if w == 0:
        return np.empty((0, h), dtype=np.float32)
    xg = xf.reshape(w, groups, group_size)
    c0 = base[0].reshape(groups, group_size)[None, :, :] + delta[:, 0, :, None]
    out = (c0 * xg).reshape(w, h).astype(np.float32, copy=False)
    if w > 1:
        c1 = base[1].reshape(groups, group_size)[None, :, :] + delta[1:, 1, :, None]
        out[1:] += (c1 * xg[:-1]).reshape(w - 1, h)
    return out


# ---------------------------------------------------------------------------
# Q4_K group-256 audit
# ---------------------------------------------------------------------------


def audit_q4_k_group256(
    source: str | os.PathLike[str] | GGUFReader, *, chunk_blocks: int = 65536
) -> dict[str, Any]:
    """Audit all Q4_K blocks for the group-256 affine special case.

    Returns counts of blocks where all eight sub-block scales (respectively
    mins) equal the first one.  Also records whether the full 16-byte
    (d,dmin,packed scales) prefixes repeat between adjacent super-blocks.
    """

    reader = source if isinstance(source, GGUFReader) else GGUFReader(source)
    total_blocks = 0
    ds_equal = 0
    ms_equal = 0
    both_equal = 0
    adjacent_pairs = 0
    adjacent_identical_prefix = 0
    ds_hist = np.zeros(64, dtype=np.int64)
    ms_hist = np.zeros(64, dtype=np.int64)
    unique_d: set[int] = set()
    unique_dmin: set[int] = set()
    q4_tensors = 0
    for info in reader.tensors.values():
        if info.type_code != GGML_TYPE_Q4_K:
            continue
        q4_tensors += 1
        blocks = reader.raw_view(info.name).reshape(-1, 144)
        prev_prefix: np.ndarray | None = None
        for start in range(0, blocks.shape[0], chunk_blocks):
            end = min(start + chunk_blocks, blocks.shape[0])
            b = np.array(blocks[start:end], dtype=np.uint8, order="C", copy=True)
            ds, ms = unpack_q4_k_scales(b[:, 4:16])
            eqd = np.all(ds == ds[:, :1], axis=1)
            eqm = np.all(ms == ms[:, :1], axis=1)
            total_blocks += b.shape[0]
            ds_equal += int(np.count_nonzero(eqd))
            ms_equal += int(np.count_nonzero(eqm))
            both_equal += int(np.count_nonzero(eqd & eqm))
            ds_hist += np.bincount(ds[:, 0], minlength=64)
            ms_hist += np.bincount(ms[:, 0], minlength=64)
            prefix = b[:, :16]
            if prev_prefix is not None:
                adjacent_pairs += 1
                adjacent_identical_prefix += int(np.array_equal(prefix[0], prev_prefix))
            if prefix.shape[0] > 1:
                adjacent_pairs += prefix.shape[0] - 1
                adjacent_identical_prefix += int(
                    np.count_nonzero(np.all(prefix[1:] == prefix[:-1], axis=1))
                )
            prev_prefix = prefix[-1].copy()
            d_bits = b[:, 0:2].copy().view("<u2").reshape(-1)
            dmin_bits = b[:, 2:4].copy().view("<u2").reshape(-1)
            unique_d.update(int(x) for x in np.unique(d_bits))
            unique_dmin.update(int(x) for x in np.unique(dmin_bits))
    return {
        "q4_k_tensors": q4_tensors,
        "total_blocks": total_blocks,
        "ds_equal_blocks": ds_equal,
        "ms_equal_blocks": ms_equal,
        "group256_blocks": both_equal,
        "all_group256": both_equal == total_blocks and total_blocks > 0,
        "ds0_histogram": ds_hist.tolist(),
        "ms0_histogram": ms_hist.tolist(),
        "adjacent_superblock_pairs": adjacent_pairs,
        "adjacent_identical_16byte_prefixes": adjacent_identical_prefix,
        "unique_d_fp16_bit_patterns": len(unique_d),
        "unique_dmin_fp16_bit_patterns": len(unique_dmin),
    }


# ---------------------------------------------------------------------------
# Candidate selector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectorGreedyResult:
    """Greedy path plus retained conditional edge scores for exact q."""

    tokens: list[int]
    candidate_ids: np.ndarray  # [K, top_k], descending unary score, ties by token id
    candidate_unary_scores: np.ndarray  # [K, top_k], float32
    conditional_edges: np.ndarray  # [K, top_k], float32 E_i[j_{i-1}, c]
    selected_indices: np.ndarray  # [K], int64 candidate rank on the greedy path
    predecessor_tokens: np.ndarray  # [K], int64 anchor at i=0 then previous draft
    projected_hidden: np.ndarray  # [K, R], BF16-rounded values stored as float32


def selector_greedy(
    mask_hidden: np.ndarray,
    unary_logits: np.ndarray,
    anchor_token_id: int,
    *,
    selector_hidden: np.ndarray,
    selector_predecessor: np.ndarray,
    selector_successor: np.ndarray,
    top_k: int = 16,
    bf16_hidden: bool = True,
    return_details: bool = False,
) -> list[int] | SelectorGreedyResult:
    """Run DFlash-2's left-to-right greedy conditional selector walk.

    Parameters
    ----------
    mask_hidden:
        [K,H] float32 hidden states for the K mask columns (anchor excluded).
    unary_logits:
        [K,V] float32 target-head scores.  They are used verbatim as ``u_i``;
        any target output multiplier / soft cap must already be included by
        the caller.
    anchor_token_id:
        Global token id of the unprocessed anchor x_F.
    selector_hidden:
        [R,H] matrix (GGUF ``selector_hidden.weight`` [H,R] reversed).
    selector_predecessor, selector_successor:
        [V,R] BF16 codebooks (GGUF [R,V] reversed).
    top_k:
        Candidate shortlist size (metadata gives 16).
    bf16_hidden:
        Round ``g_i = W_hidden h_i`` to BF16 before forming edges, matching
        the documented selector input precision.  Set False for pure-float32
        experiments.
    return_details:
        Return SelectorGreedyResult instead of just the list of K tokens.
        ``conditional_edges[i,c]`` is E_i[j_{i-1}, c]; for positive
        temperature, q_i = softmax(conditional_edges[i] / temperature).
    """

    hidden = np.asarray(mask_hidden, dtype=np.float32)
    unary = np.asarray(unary_logits, dtype=np.float32)
    w_hidden = np.asarray(selector_hidden, dtype=np.float32)
    w_pred = np.asarray(selector_predecessor, dtype=np.float32)
    w_succ = np.asarray(selector_successor, dtype=np.float32)
    if hidden.ndim != 2:
        raise ValueError(f"mask_hidden must be [K,H], got {hidden.shape}")
    k, h = hidden.shape
    if w_hidden.ndim != 2 or w_hidden.shape[1] != h:
        raise ValueError(f"selector_hidden shape {w_hidden.shape} incompatible with H={h}")
    rank = w_hidden.shape[0]
    if w_pred.ndim != 2 or w_pred.shape[1] != rank:
        raise ValueError(f"selector_predecessor shape {w_pred.shape} incompatible with R={rank}")
    if w_succ.shape != w_pred.shape:
        raise ValueError(f"selector_successor shape {w_succ.shape} != {w_pred.shape}")
    vocab = w_pred.shape[0]
    if unary.shape != (k, vocab):
        raise ValueError(f"unary_logits must be [{k},{vocab}], got {unary.shape}")
    if not isinstance(top_k, (int, np.integer)) or not (1 <= int(top_k) <= vocab):
        raise ValueError(f"invalid top_k {top_k}")
    top_k = int(top_k)
    if not isinstance(anchor_token_id, (int, np.integer)) or not (
        0 <= int(anchor_token_id) < vocab
    ):
        raise ValueError(f"anchor_token_id {anchor_token_id!r} out of range [0,{vocab})")
    anchor = int(anchor_token_id)

    g = hidden @ w_hidden.T  # [K,R], float32 GEMM
    if bf16_hidden:
        g = round_to_bf16(g)
    if not np.all(np.isfinite(g)):
        raise ValueError("non-finite selector projected hidden")
    if not np.all(np.isfinite(unary)):
        raise ValueError("non-finite unary logits")

    candidate_ids = np.empty((k, top_k), dtype=np.int64)
    candidate_unary = np.empty((k, top_k), dtype=np.float32)
    edges_selected = np.empty((k, top_k), dtype=np.float32)
    selected_indices = np.empty(k, dtype=np.int64)
    predecessor_tokens = np.empty(k, dtype=np.int64)
    tokens: list[int] = []
    predecessor = anchor

    for i in range(k):
        row = unary[i]
        # Linear-time shortlist instead of a full vocab sort. Use a partition,
        # then restore the exact stable rule (score descending, token id
        # ascending) including a possible tie at the top-k boundary.
        part = np.argpartition(-row, top_k - 1)[:top_k]
        ids = part[np.lexsort((part, -row[part]))].astype(np.int64, copy=False)
        threshold = row[ids[-1]]
        part_ties = int(np.count_nonzero(row[part] == threshold))
        all_ties = int(np.count_nonzero(row == threshold))
        if all_ties > part_ties:
            greater = np.flatnonzero(row > threshold).astype(np.int64)
            equal = np.flatnonzero(row == threshold)[: top_k - len(greater)].astype(np.int64)
            ids = np.concatenate((greater, equal))
            ids = ids[np.lexsort((ids, -row[ids]))]
        u = row[ids].astype(np.float32, copy=False)
        candidate_ids[i] = ids
        candidate_unary[i] = u
        predecessor_tokens[i] = predecessor

        w_pred_row = w_pred[predecessor]  # [R]
        w_succ_rows = w_succ[ids]  # [top_k,R]
        # E_i[p,c] = u_i[c] + sum_r W_pred[pred,r] * g_i[r] * W_succ[C_i[c],r]
        pred_weighted = w_pred_row * g[i]
        interaction = np.sum(w_succ_rows * pred_weighted[None, :], axis=1, dtype=np.float32)
        edges = (u + interaction).astype(np.float32, copy=False)
        edges_selected[i] = edges
        chosen_rank = int(np.argmax(edges))  # first maximum == lowest candidate rank
        selected_indices[i] = chosen_rank
        token = int(ids[chosen_rank])
        tokens.append(token)
        predecessor = token

    if not return_details:
        return tokens
    return SelectorGreedyResult(
        tokens=tokens,
        candidate_ids=candidate_ids,
        candidate_unary_scores=candidate_unary,
        conditional_edges=edges_selected,
        selected_indices=selected_indices,
        predecessor_tokens=predecessor_tokens,
        projected_hidden=g,
    )


# ---------------------------------------------------------------------------
# Full DFlash-2 draft model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProposalResult:
    """Detailed result returned by ``propose(..., return_details=True)``."""

    tokens: list[int]
    hidden: np.ndarray  # [W,H] final encoder norm, including anchor column
    mask_hidden: np.ndarray  # [K,H] final norm columns 1..K
    unary_logits: np.ndarray  # [K,V] callback result, float32
    selector: SelectorGreedyResult


class MuseDFlashDraft:
    """NumPy DFlash-2 drafter for the Muse Glimmer 1.5 Q4_K reference file.

    See the module docstring and ``experiments/dflash-ref-notes.md`` for the
    callback contracts.  Context state is append-only until ``reset()``;
    weights are read lazily and cached in optional float32 form.
    """

    _SMALL_WEIGHT_BYTES = 1 << 20

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        embedding_fn: Callable[[Sequence[int] | np.ndarray], np.ndarray] | None = None,
        lm_head_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        unary_logits_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        cache_weights: bool = True,
        unary_scale: float = 1.0,
        unary_softcap: float | None = None,
        selector_bf16_hidden: bool = True,
    ):
        if lm_head_fn is not None and unary_logits_fn is not None:
            raise ValueError("pass only one of lm_head_fn and unary_logits_fn")
        self.path = os.fspath(path)
        self.reader = GGUFReader(self.path)
        self.embedding_fn = embedding_fn
        self.lm_head_fn = lm_head_fn if lm_head_fn is not None else unary_logits_fn
        self.cache_weights = bool(cache_weights)
        if not math.isfinite(float(unary_scale)):
            raise ValueError("unary_scale must be finite")
        if unary_softcap is not None and (
            not math.isfinite(float(unary_softcap)) or float(unary_softcap) <= 0.0
        ):
            raise ValueError("unary_softcap must be finite and positive or None")
        self.unary_scale = float(unary_scale)
        self.unary_softcap = None if unary_softcap is None else float(unary_softcap)
        self.selector_bf16_hidden = bool(selector_bf16_hidden)
        self._weight_cache: dict[str, np.ndarray] = {}
        self._read_config()
        self._validate_manifest()
        self._inv_freq = np.power(
            np.float64(self.rope_theta),
            -2.0 * np.arange(self.head_dim // 2, dtype=np.float64) / float(self.head_dim),
        )
        self._ctx_k: list[np.ndarray] = []
        self._ctx_v: list[np.ndarray] = []
        self._ctx_start: int | None = None
        self._frontier = 0
        self.reset()

    # ---- Metadata and manifest -------------------------------------------------

    def _read_config(self) -> None:
        m = self.reader.metadata
        required = (
            "dflash.block_count",
            "dflash.embedding_length",
            "dflash.feed_forward_length",
            "dflash.attention.head_count",
            "dflash.attention.head_count_kv",
            "dflash.attention.key_length",
            "dflash.attention.value_length",
            "dflash.attention.causal",
            "dflash.rope.freq_base",
            "dflash.attention.layer_norm_rms_epsilon",
            "dflash.block_size",
            "dflash.conv_kernel_size",
            "dflash.conv_group_size",
            "dflash.selector_rank",
            "dflash.selector_top_k",
            "dflash.target_layers",
            "dflash.attention.sliding_window",
            "dflash.attention.sliding_window_pattern",
        )
        missing = [key for key in required if key not in m]
        if missing:
            raise GGUFError(f"missing DFlash metadata keys: {missing}")
        if m.get("general.architecture") != "dflash":
            raise GGUFError(
                f"expected general.architecture='dflash', got {m.get('general.architecture')!r}"
            )
        self.n_layers = int(m["dflash.block_count"])
        self.hidden_size = int(m["dflash.embedding_length"])
        self.ffn_size = int(m["dflash.feed_forward_length"])
        self.n_heads = int(m["dflash.attention.head_count"])
        self.n_kv_heads = int(m["dflash.attention.head_count_kv"])
        self.head_dim = int(m["dflash.attention.key_length"])
        self.value_dim = int(m["dflash.attention.value_length"])
        self.eps = float(m["dflash.attention.layer_norm_rms_epsilon"])
        self.rope_theta = float(m["dflash.rope.freq_base"])
        self.block_size = int(m["dflash.block_size"])
        self.conv_taps = int(m["dflash.conv_kernel_size"])
        self.conv_group = int(m["dflash.conv_group_size"])
        self.selector_rank = int(m["dflash.selector_rank"])
        self.selector_top_k = int(m["dflash.selector_top_k"])
        self.target_layers = tuple(int(x) for x in m["dflash.target_layers"])
        self.sliding_window = int(m["dflash.attention.sliding_window"])
        self.causal = bool(m["dflash.attention.causal"])
        pattern = list(m["dflash.attention.sliding_window_pattern"])
        self.mask_token_id = int(m.get("tokenizer.ggml.mask_token_id", -1))
        if self.mask_token_id < 0:
            if "dflash.mask_token_id" in m:
                self.mask_token_id = int(m["dflash.mask_token_id"])
            else:
                raise GGUFError("GGUF metadata has no mask token id")

        if self.n_layers < 1 or self.hidden_size < 1 or self.ffn_size < 1:
            raise GGUFError("invalid non-positive DFlash geometry")
        if self.head_dim != self.value_dim or self.head_dim % 2:
            raise GGUFError("DFlash reference requires equal, even Q/K and V head dimensions")
        if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads:
            raise GGUFError("attention head counts are incompatible with GQA")
        if self.causal:
            raise NotImplementedError("this reference implements non-causal Muse Glimmer 1.5 DFlash-2")
        if len(pattern) != self.n_layers or not all(bool(x) for x in pattern):
            raise NotImplementedError("reference supports only all-local sliding-window DFlash-2")
        if self.sliding_window < 1 or self.eps <= 0 or self.rope_theta <= 0:
            raise GGUFError("invalid negative/zero sliding window, epsilon or RoPE theta")
        if self.conv_taps != 2:
            raise NotImplementedError("DFlash-2 reference implements the documented two-tap convolution")
        if self.conv_group <= 0 or self.hidden_size % self.conv_group:
            raise GGUFError("conv_group_size must divide hidden width")
        if self.block_size < 2:
            raise GGUFError("block_size must include an anchor and at least one mask")
        self.max_proposals = self.block_size - 1
        self.feature_dim = len(self.target_layers) * self.hidden_size

    def _validate_manifest(self) -> None:
        pred_info = self.reader.tensors.get("selector_predecessor.weight")
        if pred_info is None or len(pred_info.dims) != 2:
            raise GGUFError("missing/invalid selector_predecessor.weight")
        self.vocab_size = int(pred_info.dims[1])
        h = self.hidden_size
        ffn = self.ffn_size
        qdim = self.n_heads * self.head_dim
        kvdim = self.n_kv_heads * self.value_dim
        groups = h // self.conv_group
        conv_out = 2 * self.conv_taps * groups
        expected: dict[str, tuple[tuple[int, ...], int]] = {
            "selector_hidden.weight": ((h, self.selector_rank), GGML_TYPE_BF16),
            "selector_predecessor.weight": ((self.selector_rank, self.vocab_size), GGML_TYPE_BF16),
            "selector_successor.weight": ((self.selector_rank, self.vocab_size), GGML_TYPE_BF16),
            "fc.weight": ((self.feature_dim, h), GGML_TYPE_Q4_K),
            "enc.output_norm.weight": ((h,), GGML_TYPE_F32),
            "output_norm.weight": ((h,), GGML_TYPE_F32),
        }
        for layer in range(self.n_layers):
            p = f"blk.{layer}."
            expected.update(
                {
                    p + "attn_norm.weight": ((h,), GGML_TYPE_F32),
                    p + "ffn_norm.weight": ((h,), GGML_TYPE_F32),
                    p + "attn_q_norm.weight": ((self.head_dim,), GGML_TYPE_F32),
                    p + "attn_k_norm.weight": ((self.head_dim,), GGML_TYPE_F32),
                    p + "attn_q.weight": ((h, qdim), GGML_TYPE_Q4_K),
                    p + "attn_k.weight": ((h, kvdim), GGML_TYPE_Q4_K),
                    p + "attn_v.weight": ((h, kvdim), GGML_TYPE_Q4_K),
                    p + "attn_output.weight": ((qdim, h), GGML_TYPE_Q4_K),
                    p + "ffn_gate.weight": ((h, ffn), GGML_TYPE_Q4_K),
                    p + "ffn_up.weight": ((h, ffn), GGML_TYPE_Q4_K),
                    p + "ffn_down.weight": ((ffn, h), GGML_TYPE_Q4_K),
                    p + "attn_conv_base": ((h, 2, 2), GGML_TYPE_F32),
                    p + "ffn_conv_base": ((h, 2, 2), GGML_TYPE_F32),
                    p + "attn_conv_proj.weight": ((h, conv_out), GGML_TYPE_BF16),
                    p + "ffn_conv_proj.weight": ((h, conv_out), GGML_TYPE_BF16),
                }
            )
        for name, (dims, code) in expected.items():
            info = self.reader.tensors.get(name)
            if info is None:
                raise GGUFError(f"required tensor missing: {name}")
            if info.dims != dims:
                raise GGUFError(f"{name}: expected dims {dims}, got {info.dims}")
            if info.type_code != code:
                expected_name = GGML_TYPE_LAYOUT[code][0]
                raise GGUFError(
                    f"{name}: expected ggml type {expected_name} ({code}), "
                    f"got {info.type_name} ({info.type_code})"
                )
        extra = set(self.reader.tensors) - set(expected)
        if extra:
            raise GGUFError(f"unexpected tensors in DFlash manifest: {sorted(extra)}")

    # ---- Weight access ---------------------------------------------------------

    def _weight(self, name: str) -> np.ndarray:
        cached = self._weight_cache.get(name)
        if cached is not None:
            return cached
        info = self.reader.tensors[name]
        arr = self.reader.load_tensor(name)
        if self.cache_weights or info.nbytes <= self._SMALL_WEIGHT_BYTES:
            self._weight_cache[name] = arr
        return arr

    def clear_weight_cache(self) -> None:
        """Release all lazily cached float32 weights (context state is kept)."""

        self._weight_cache.clear()

    @property
    def cached_weight_bytes(self) -> int:
        return int(sum(arr.nbytes for arr in self._weight_cache.values()))

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        w = self._weight(name)
        xf = np.asarray(x, dtype=np.float32)
        if xf.ndim == 1:
            return np.asarray(w @ xf, dtype=np.float32)
        if xf.ndim != 2:
            raise ValueError(f"linear input must be 1D or 2D, got {xf.shape}")
        return np.asarray(xf @ w.T, dtype=np.float32)

    # ---- Context ---------------------------------------------------------------

    @property
    def frontier(self) -> int:
        """Absolute position F of the next unprocessed token (context end)."""

        return self._frontier

    @property
    def context_start(self) -> int | None:
        return self._ctx_start

    def reset(self) -> None:
        """Clear sequence context/ring state; cached weights are retained."""

        self._ctx_start = None
        self._frontier = 0
        if not self._ctx_k:
            for _ in range(self.n_layers):
                self._ctx_k.append(
                    np.zeros(
                        (self.sliding_window, self.n_kv_heads, self.value_dim),
                        dtype=np.float32,
                    )
                )
                self._ctx_v.append(
                    np.zeros(
                        (self.sliding_window, self.n_kv_heads, self.value_dim),
                        dtype=np.float32,
                    )
                )
        else:
            # Stale ring bytes are never read before being overwritten, but
            # zeroing makes reset semantics explicit for debugging.
            for ring in self._ctx_k:
                ring.fill(0)
            for ring in self._ctx_v:
                ring.fill(0)

    def project_context(self, features_array: np.ndarray) -> np.ndarray:
        """Project concatenated target tap features [T,5*H] into c_t [T,H]."""

        f = np.asarray(features_array, dtype=np.float32)
        if f.ndim != 2 or f.shape[1] != self.feature_dim:
            raise ValueError(
                f"features_array must have shape [T,{self.feature_dim}], got {f.shape}"
            )
        if f.shape[0] == 0:
            return np.empty((0, self.hidden_size), dtype=np.float32)
        projected = self._linear(f, "fc.weight")
        return plain_rmsnorm(projected, self._weight("enc.output_norm.weight"), self.eps)

    def _apply_rope(self, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        return apply_rope_split_half(x, positions, self.rope_theta, inv_freq=self._inv_freq)

    def update_context(
        self, features_array: np.ndarray, base_pos: int | None = None
    ) -> None:
        """Append processed target features as context K/V.

        ``features_array`` has shape [T,5*H] for absolute positions
        ``base_pos .. base_pos+T-1``.  The first call may start at any
        non-negative ``base_pos``; later calls must continue at the current
        frontier (``base_pos == draft.frontier``).  ``base_pos=None`` means
        the current frontier (0 before any update).  Because all five layers
        are local with window S, only the final min(T,S) positions need K/V
        projection and storage.
        """

        f = np.asarray(features_array, dtype=np.float32)
        if f.ndim != 2 or f.shape[1] != self.feature_dim:
            raise ValueError(
                f"features_array must have shape [T,{self.feature_dim}], got {f.shape}"
            )
        if base_pos is None:
            base_pos = self._frontier
        base_pos = int(base_pos)
        if base_pos < 0:
            raise ValueError("base_pos must be non-negative")
        t = f.shape[0]
        if t == 0:
            return
        if self._ctx_start is not None and base_pos != self._frontier:
            raise ValueError(
                f"update_context expects contiguous positions at frontier {self._frontier}, "
                f"got base_pos={base_pos}; call reset() to start a new sequence"
            )
        new_frontier = base_pos + t
        keep = min(t, self.sliding_window)
        tail = f[t - keep :]
        c_tail = self.project_context(tail)
        start_pos = new_frontier - keep
        positions = np.arange(start_pos, new_frontier, dtype=np.int64)
        slots = positions % self.sliding_window
        for layer in range(self.n_layers):
            prefix = f"blk.{layer}."
            k = self._linear(c_tail, prefix + "attn_k.weight").reshape(
                keep, self.n_kv_heads, self.value_dim
            )
            k = plain_rmsnorm(k, self._weight(prefix + "attn_k_norm.weight"), self.eps)
            k = self._apply_rope(k, positions)
            v = self._linear(c_tail, prefix + "attn_v.weight").reshape(
                keep, self.n_kv_heads, self.value_dim
            )
            self._ctx_k[layer][slots] = k
            self._ctx_v[layer][slots] = v
        if self._ctx_start is None:
            self._ctx_start = base_pos
        self._frontier = new_frontier

    # ---- Attention and full masked-block forward -------------------------------

    def _attention(
        self,
        layer: int,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        positions: np.ndarray,
    ) -> np.ndarray:
        """Non-causal local GQA over live ring context plus the query block."""

        width = q.shape[0]
        s = self.sliding_window
        frontier = self._frontier
        if self._ctx_start is None:
            n_ctx = 0
        else:
            n_ctx = min(frontier - self._ctx_start, s)
        if n_ctx > 0:
            ctx_positions = np.arange(frontier - n_ctx, frontier, dtype=np.int64)
            slots = ctx_positions % s
            k_ctx = self._ctx_k[layer][slots]
            v_ctx = self._ctx_v[layer][slots]
            all_positions = np.concatenate((ctx_positions, positions))
            keys = np.concatenate((k_ctx, k), axis=0)
            values = np.concatenate((v_ctx, v), axis=0)
        else:
            all_positions = positions
            keys = k
            values = v

        n_keys = keys.shape[0]
        # |p_key - p_query| < S; query columns are mutually visible because
        # K < S for the supported block widths.
        allowed = np.abs(all_positions[None, :] - positions[:, None]) < s
        # q [W, n_heads, D] has contiguous groups of n_rep query heads per KV head.
        n_rep = self.n_heads // self.n_kv_heads
        q_grouped = (
            q.reshape(width, self.n_kv_heads, n_rep, self.head_dim)
            .transpose(1, 2, 0, 3)
            .reshape(self.n_kv_heads, n_rep * width, self.head_dim)
        )
        keys_t = keys.transpose(1, 2, 0)  # [kv, D, N]
        scores = np.matmul(q_grouped, keys_t).reshape(
            self.n_kv_heads, n_rep, width, n_keys
        )
        scores = scores * np.float32(1.0 / math.sqrt(self.head_dim))
        scores = np.where(
            allowed[None, None, :, :], scores, np.float32(-np.inf)
        ).astype(np.float32, copy=False)
        row_max = np.max(scores, axis=-1, keepdims=True)
        exponentials = np.exp(scores - row_max)
        probabilities = exponentials / np.sum(
            exponentials, axis=-1, keepdims=True, dtype=np.float32
        )
        attended = np.matmul(
            probabilities.reshape(self.n_kv_heads, n_rep * width, n_keys),
            values.transpose(1, 0, 2),
        )  # [kv, n_rep*W, D]
        attended = (
            attended.reshape(self.n_kv_heads, n_rep, width, self.head_dim)
            .transpose(2, 0, 1, 3)
            .reshape(width, self.n_heads * self.head_dim)
        )
        return np.asarray(attended, dtype=np.float32)

    def _forward_block(self, embeddings: np.ndarray, positions: np.ndarray) -> np.ndarray:
        x = np.array(embeddings, dtype=np.float32, order="C", copy=True)
        if x.ndim != 2 or x.shape[1] != self.hidden_size:
            raise ValueError(f"block embeddings must be [W,{self.hidden_size}], got {x.shape}")
        width = x.shape[0]
        expected_positions = np.arange(self._frontier, self._frontier + width, dtype=np.int64)
        if not np.array_equal(np.asarray(positions, dtype=np.int64), expected_positions):
            raise ValueError("block positions must be frontier .. frontier+W-1")
        h = self.hidden_size
        ffn = self.ffn_size
        groups = h // self.conv_group
        qdim = self.n_heads * self.head_dim
        kvdim = self.n_kv_heads * self.value_dim
        eps = self.eps

        for layer in range(self.n_layers):
            prefix = f"blk.{layer}."
            # ---- Attention branch with dynamic input/output convolution ----
            n = plain_rmsnorm(x, self._weight(prefix + "attn_norm.weight"), eps)
            delta_a = (self._linear(n, prefix + "attn_conv_proj.weight")).reshape(
                width, 2, self.conv_taps, groups
            )
            base_a = self._weight(prefix + "attn_conv_base")
            prepared_a = dynamic_grouped_conv_side(
                n, base_a[0], delta_a[:, 0], self.conv_group
            )

            q = self._linear(prepared_a, prefix + "attn_q.weight").reshape(
                width, self.n_heads, self.head_dim
            )
            q = plain_rmsnorm(q, self._weight(prefix + "attn_q_norm.weight"), eps)
            q = self._apply_rope(q, positions)
            k = self._linear(prepared_a, prefix + "attn_k.weight").reshape(
                width, self.n_kv_heads, self.value_dim
            )
            k = plain_rmsnorm(k, self._weight(prefix + "attn_k_norm.weight"), eps)
            k = self._apply_rope(k, positions)
            v = self._linear(prepared_a, prefix + "attn_v.weight").reshape(
                width, self.n_kv_heads, self.value_dim
            )
            attended = self._attention(layer, q, k, v, expected_positions)
            projected_a = self._linear(attended, prefix + "attn_output.weight").reshape(
                width, h
            )
            finished_a = dynamic_grouped_conv_side(
                projected_a, base_a[1], delta_a[:, 1], self.conv_group
            )
            y = (x + finished_a).astype(np.float32, copy=False)

            # ---- MLP branch: ffn_norm is the post-attention norm ------------
            m = plain_rmsnorm(y, self._weight(prefix + "ffn_norm.weight"), eps)
            delta_m = (self._linear(m, prefix + "ffn_conv_proj.weight")).reshape(
                width, 2, self.conv_taps, groups
            )
            base_m = self._weight(prefix + "ffn_conv_base")
            prepared_m = dynamic_grouped_conv_side(
                m, base_m[0], delta_m[:, 0], self.conv_group
            )
            gate = self._linear(prepared_m, prefix + "ffn_gate.weight").reshape(width, ffn)
            up = self._linear(prepared_m, prefix + "ffn_up.weight").reshape(width, ffn)
            hidden_mlp = (silu(gate) * up).astype(np.float32, copy=False)
            down = self._linear(hidden_mlp, prefix + "ffn_down.weight").reshape(width, h)
            finished_m = dynamic_grouped_conv_side(
                down, base_m[1], delta_m[:, 1], self.conv_group
            )
            x = (y + finished_m).astype(np.float32, copy=False)

        return plain_rmsnorm(x, self._weight("output_norm.weight"), eps)

    # ---- Proposal --------------------------------------------------------------

    def selector_greedy(
        self,
        mask_hidden: np.ndarray,
        unary_logits: np.ndarray,
        anchor_token_id: int,
        *,
        bf16_hidden: bool = True,
        return_details: bool = False,
    ) -> list[int] | SelectorGreedyResult:
        """Selector walk using this draft's three BF16 selector matrices."""

        return selector_greedy(
            mask_hidden,
            unary_logits,
            anchor_token_id,
            selector_hidden=self._weight("selector_hidden.weight"),
            selector_predecessor=self._weight("selector_predecessor.weight"),
            selector_successor=self._weight("selector_successor.weight"),
            top_k=self.selector_top_k,
            bf16_hidden=bf16_hidden,
            return_details=return_details,
        )

    def propose(
        self,
        anchor_token_id: int,
        K: int = 15,
        lm_head_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        embedding_fn: Callable[[Sequence[int] | np.ndarray], np.ndarray] | None = None,
        unary_logits_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        anchor_embedding: np.ndarray | None = None,
        mask_embedding: np.ndarray | None = None,
        return_details: bool = False,
        unary_scale: float | Any = _UNSET,
        unary_softcap: float | None | Any = _UNSET,
        selector_bf16_hidden: bool | Any = _UNSET,
    ) -> list[int] | ProposalResult:
        """Run one masked block of K proposals and return greedy draft tokens.

        ``anchor_token_id`` is x_F.  Supply embeddings either through
        ``embedding_fn([anchor_id, mask_id, ...]) -> [W,H]`` or directly as
        ``anchor_embedding`` and ``mask_embedding`` vectors of length H.

        ``lm_head_fn(mask_hidden) -> [K,V]`` (also accepted as
        ``unary_logits_fn`` or at construction) must return target-head scores
        for the K mask columns in float32-compatible form.  By default the
        callback output is used verbatim as ``u_i``.  To let the reference
        apply the target's documented logit postprocessing to raw logits,
        pass ``unary_scale=0.1961161345243454`` and ``unary_softcap=20.0``
        (either here or at construction).  Alternatively leave the defaults
        and perform that same multiply-then-softcap inside the callback.
        Sending already-softcapped scores through the transform twice is not
        equivalent, so choose exactly one layer.
        """

        if lm_head_fn is not None and unary_logits_fn is not None:
            raise ValueError("pass only one of lm_head_fn and unary_logits_fn")
        if not isinstance(K, (int, np.integer)) or not (1 <= int(K) <= self.max_proposals):
            raise ValueError(
                f"K must be an integer in [1,{self.max_proposals}] for block_size={self.block_size}"
            )
        K = int(K)
        if not isinstance(anchor_token_id, (int, np.integer)):
            raise ValueError("anchor_token_id must be an integer")
        anchor = int(anchor_token_id)
        if not (0 <= anchor < self.vocab_size):
            raise ValueError(f"anchor_token_id {anchor} outside vocabulary [0,{self.vocab_size})")
        head_fn = lm_head_fn if lm_head_fn is not None else unary_logits_fn
        if head_fn is None:
            head_fn = self.lm_head_fn
        if head_fn is None:
            raise ValueError(
                "propose requires a target unary-logit callback "
                "(lm_head_fn/unary_logits_fn); the draft GGUF has no lm_head"
            )

        if (anchor_embedding is None) != (mask_embedding is None):
            raise ValueError("provide both anchor_embedding and mask_embedding, or neither")
        width = K + 1
        if anchor_embedding is not None:
            a = np.asarray(anchor_embedding, dtype=np.float32)
            m = np.asarray(mask_embedding, dtype=np.float32)
            if a.ndim == 2 and a.shape[0] == 1:
                a = a[0]
            if m.ndim == 2 and m.shape[0] == 1:
                m = m[0]
            if a.shape != (self.hidden_size,) or m.shape != (self.hidden_size,):
                raise ValueError(
                    f"anchor_embedding and mask_embedding must be [{self.hidden_size}]"
                )
            embeddings = np.empty((width, self.hidden_size), dtype=np.float32)
            embeddings[0] = a
            embeddings[1:] = m[None, :]
        else:
            embed = embedding_fn if embedding_fn is not None else self.embedding_fn
            if embed is None:
                raise ValueError(
                    "propose requires embedding_fn or anchor_embedding/mask_embedding"
                )
            token_ids = np.asarray([anchor] + [self.mask_token_id] * K, dtype=np.int64)
            raw_emb = embed(token_ids)
            embeddings = np.asarray(raw_emb, dtype=np.float32)
            if embeddings.shape != (width, self.hidden_size):
                raise ValueError(
                    f"embedding_fn returned {embeddings.shape}, expected ({width},{self.hidden_size})"
                )

        positions = np.arange(self._frontier, self._frontier + width, dtype=np.int64)
        hidden = self._forward_block(embeddings, positions)
        mask_hidden = np.ascontiguousarray(hidden[1:], dtype=np.float32)
        raw_unary = np.asarray(head_fn(mask_hidden), dtype=np.float32)
        if raw_unary.shape != (K, self.vocab_size):
            raise ValueError(
                f"unary logit callback returned {raw_unary.shape}, expected ({K},{self.vocab_size})"
            )
        scale = self.unary_scale if unary_scale is _UNSET else float(unary_scale)
        softcap = self.unary_softcap if unary_softcap is _UNSET else unary_softcap
        unary = postprocess_unary_logits(raw_unary, scale=scale, softcap=softcap)
        bf16_hidden = (
            self.selector_bf16_hidden
            if selector_bf16_hidden is _UNSET
            else bool(selector_bf16_hidden)
        )
        details = self.selector_greedy(
            mask_hidden,
            unary,
            anchor,
            bf16_hidden=bf16_hidden,
            return_details=True,
        )
        assert isinstance(details, SelectorGreedyResult)
        if return_details:
            return ProposalResult(
                tokens=details.tokens,
                hidden=hidden,
                mask_hidden=mask_hidden,
                unary_logits=unary,
                selector=details,
            )
        return details.tokens


__all__ = [
    "GGML_TYPE_LAYOUT",
    "GGML_TYPE_F32",
    "GGML_TYPE_F16",
    "GGML_TYPE_Q4_0",
    "GGML_TYPE_Q4_1",
    "GGML_TYPE_Q8_0",
    "GGML_TYPE_Q4_K",
    "GGML_TYPE_Q6_K",
    "GGML_TYPE_BF16",
    "MUSE_GLIMMER_1_5_TARGET_LOGIT_SCALE",
    "MUSE_GLIMMER_1_5_TARGET_LOGIT_SOFTCAP",
    "GGUFError",
    "UnsupportedGGMLTypeError",
    "TensorInfo",
    "GGUFReader",
    "ProposalResult",
    "SelectorGreedyResult",
    "MuseDFlashDraft",
    "audit_q4_k_group256",
    "apply_rope_split_half",
    "bf16_to_float32",
    "dequantize_q4_k",
    "dequantize_raw",
    "dynamic_grouped_conv_side",
    "plain_rmsnorm",
    "postprocess_unary_logits",
    "round_to_bf16",
    "selector_greedy",
    "sha256_file",
    "silu",
    "unpack_q4_k_scales",
]
