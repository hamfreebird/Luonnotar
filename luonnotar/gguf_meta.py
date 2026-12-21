"""Small, dependency-free GGUF v3 metadata reader used by the Python front end.

Only metadata is read here. Weight/tensor access lives in the native core so that the
front end never needs to allocate or touch a 15 GB model file.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, BinaryIO


class GGUFError(RuntimeError):
    pass


_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise GGUFError(f"unexpected end of file: wanted {n} bytes, got {len(data)}")
    return data


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_string(f: BinaryIO) -> str:
    n = _read_u64(f)
    raw = _read_exact(f, n)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GGUFError(f"invalid UTF-8 in GGUF string: {exc}") from exc


def _read_value(f: BinaryIO, value_type: int) -> Any:
    if value_type == _TYPE_STRING:
        return _read_string(f)
    if value_type == _TYPE_ARRAY:
        element_type = _read_u32(f)
        count = _read_u64(f)
        if element_type == _TYPE_STRING:
            return [_read_string(f) for _ in range(count)]
        if element_type in _SCALAR_STRUCTS:
            fmt, size = _SCALAR_STRUCTS[element_type]
            raw = _read_exact(f, count * size)
            if count == 0:
                return []
            return list(struct.unpack(f"<{count}{fmt}", raw))
        return [_read_value(f, element_type) for _ in range(count)]
    scalar = _SCALAR_STRUCTS.get(value_type)
    if scalar is None:
        raise GGUFError(f"unsupported GGUF metadata value type {value_type}")
    fmt, size = scalar
    return struct.unpack(f"<{fmt}", _read_exact(f, size))[0]


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read the GGUF header and metadata key/value table.

    Returns ``version``, ``tensor_count``, ``metadata_kv_count``, ``fields`` and
    ``metadata_end_offset`` (offset of the tensor-info table).
    """

    path = Path(path)
    if not path.is_file():
        sidecar = Path(str(path) + ".meta.json")
        if not sidecar.is_file():
            raise FileNotFoundError(f"GGUF file and metadata sidecar not found: {path}")
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        # Sidecars created by read_gguf_metadata() have the same top-level
        # structure. Older exported sidecars store the fields dict directly.
        if "fields" in data and isinstance(data["fields"], dict):
            return data
        fields = data if isinstance(data, dict) else {}
        return {
            "version": int(data.get("version", 3)) if isinstance(data, dict) else 3,
            "tensor_count": int(data.get("tensor_count", 0)) if isinstance(data, dict) else 0,
            "metadata_kv_count": int(data.get("metadata_kv_count", len(fields)))
            if isinstance(data, dict) else len(fields),
            "fields": fields,
            "metadata_end_offset": int(data.get("metadata_end_offset", 0))
            if isinstance(data, dict) else 0,
        }
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise GGUFError(f"{path} is not a GGUF file (magic={magic!r})")
        version = _read_u32(f)
        if version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version {version}")
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        fields: dict[str, Any] = {}
        # A few dict lookups are hot in callers; keep insertion order from the file.
        for _ in range(kv_count):
            key = _read_string(f)
            value_type = _read_u32(f)
            fields[key] = _read_value(f, value_type)
        end_offset = f.tell()
    return {
        "version": version,
        "tensor_count": tensor_count,
        "metadata_kv_count": kv_count,
        "fields": fields,
        "metadata_end_offset": end_offset,
    }


def read_gguf_fields(path: str | Path) -> dict[str, Any]:
    return read_gguf_metadata(path)["fields"]
