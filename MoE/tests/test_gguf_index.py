from __future__ import annotations

from pathlib import Path
import struct

from moe_research.gguf_index import (
    QUANT_LAYOUTS,
    TensorInfo,
    contiguous_verified_prefix,
    read_gguf_index,
)


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(key: str, value: str) -> bytes:
    return _s(key) + struct.pack("<I", 8) + _s(value)


def _kv_u32(key: str, value: int) -> bytes:
    return _s(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def test_quant_layouts_cover_model_types():
    assert QUANT_LAYOUTS[12].name == "Q4_K" and QUANT_LAYOUTS[12].block_bytes == 144
    assert QUANT_LAYOUTS[14].name == "Q6_K" and QUANT_LAYOUTS[14].block_bytes == 210
    assert QUANT_LAYOUTS[39].name == "MXFP4" and QUANT_LAYOUTS[39].block_bytes == 17
    t = TensorInfo("x", (4, 4, 2, 1), 39, 0)
    assert t.n_elements == 32 and t.nbytes == 17


def test_parse_minimal_v3_and_alignment(tmp_path: Path):
    p = tmp_path / "mini.gguf"
    parts = [
        b"GGUF",
        struct.pack("<I", 3),
        struct.pack("<Q", 1),  # one tensor
        struct.pack("<Q", 4),  # four KVs
        _kv_u32("general.alignment", 32),
        _kv_str("general.architecture", "nemochonk"),
        _kv_u32("nemochonk.block_count", 1),
        _s("tokenizer.ggml.tokens")
        + struct.pack("<I", 9)
        + struct.pack("<I", 8)
        + struct.pack("<Q", 130),
    ]
    # Append a large string array of 130 one-byte-or-more strings.
    for i in range(130):
        parts.append(_s(f"t{i}"))
    # tensor directory: name, ndim, dims, type, offset
    parts.append(_s("blk.0.ffn_up_exps.weight"))
    parts.append(struct.pack("<I", 4) + struct.pack("<QQQQ", 4, 4, 2, 1))
    parts.append(struct.pack("<I", 39) + struct.pack("<Q", 0))
    body = b"".join(parts)
    pad = (-len(body)) % 32
    p.write_bytes(body + b"\0" * pad + b"\xaa" * 17)

    idx = read_gguf_index(p)
    assert idx.version == 3 and idx.tensor_count == 1 and len(idx.tensors) == 1
    assert idx.metadata["tokenizer.ggml.tokens"] == {"kind": "string_array", "count": 130}
    assert idx.tensors[0].nbytes == 17
    assert idx.data_offset % 32 == 0
    assert idx.data_offset + 17 == p.stat().st_size
    assert idx.layout_total_bytes == p.stat().st_size


def test_contiguous_verified_prefix_uses_only_contiguous_chunks(tmp_path: Path):
    part = tmp_path / "model.gguf.part"
    part.write_bytes(b"x" * 100)
    (tmp_path / "model.gguf.part.chunks").write_text("0\n2\n3\n", encoding="utf-8")
    prefix, info = contiguous_verified_prefix(part, chunk_size=32)
    assert prefix == 32
    assert info["contiguous_completed_chunks"] == 1
    assert info["completed_chunks"] == 3

    # Missing chunk 0 means there is no verified prefix.
    (tmp_path / "model.gguf.part.chunks").write_text("1\n2\n", encoding="utf-8")
    assert contiguous_verified_prefix(part, chunk_size=32)[0] == 0

    # A finalized file without state is entirely readable.
    (tmp_path / "model.gguf.part.chunks").unlink()
    assert contiguous_verified_prefix(part, chunk_size=32)[0] == 100
