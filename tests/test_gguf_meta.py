from __future__ import annotations

import struct
import json
from pathlib import Path

import pytest

from luonnotar.core import ensure_prepared
from luonnotar.gguf_meta import GGUFError, read_gguf_metadata


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_toy_gguf(path: Path) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 4)
    buf += _s("general.architecture") + struct.pack("<I", 8) + _s("toy")
    buf += _s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    buf += _s("toy.float") + struct.pack("<I", 6) + struct.pack("<f", 1.25)
    buf += _s("toy.array") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2) + _s("a") + _s("b")
    path.write_bytes(buf)


def test_read_toy_gguf(tmp_path: Path) -> None:
    p = tmp_path / "toy.gguf"
    _build_toy_gguf(p)
    m = read_gguf_metadata(p)
    assert m["version"] == 3
    assert m["metadata_kv_count"] == 4
    assert m["fields"]["general.architecture"] == "toy"
    assert m["fields"]["toy.float"] == pytest.approx(1.25)
    assert m["fields"]["toy.array"] == ["a", "b"]


def test_reject_bad_magic(tmp_path: Path) -> None:
    p = tmp_path / "bad.gguf"
    p.write_bytes(b"NOPE" + b"\0" * 32)
    with pytest.raises(GGUFError):
        read_gguf_metadata(p)


def test_read_metadata_sidecar_without_gguf(tmp_path: Path) -> None:
    p = tmp_path / "toy.gguf"
    _build_toy_gguf(p)
    meta = read_gguf_metadata(p)
    Path(str(p) + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    p.unlink()
    loaded = read_gguf_metadata(p)
    assert loaded["fields"]["general.architecture"] == "toy"
    assert loaded["tensor_count"] == 0


def test_read_exported_fields_sidecar(tmp_path: Path) -> None:
    p = tmp_path / "exported.gguf"
    Path(str(p) + ".meta.json").write_text(json.dumps({"general.architecture": "toy", "x": 2}),
                                             encoding="utf-8")
    loaded = read_gguf_metadata(p)
    assert loaded["fields"] == {"general.architecture": "toy", "x": 2}


def test_ensure_prepared_accepts_existing_lnf_without_gguf(tmp_path: Path) -> None:
    p = tmp_path / "toy.gguf"
    lnf = tmp_path / "luonnotar-cache" / "toy" / "weights.lnf"
    lnf.parent.mkdir(parents=True)
    lnf.write_bytes(b"LNF1")
    assert ensure_prepared(p) == lnf
