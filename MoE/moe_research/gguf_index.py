"""Read-only GGUF v3 index parser and block-quant layout helpers.

The parser only reads metadata and the tensor directory. It never maps or
loads tensor payloads, so it can safely inspect the beginning of a GGUF file
whose download has completed a verified contiguous prefix.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import struct
from typing import Any


class GGUFError(RuntimeError):
    """Raised for malformed, unsupported, or truncated GGUF data."""


@dataclass(frozen=True)
class QuantLayout:
    name: str
    block_elements: int
    block_bytes: int


# Only layouts needed by the target models are used for byte accounting. They
# are verified against the tensor offsets in the real files by tests/audit.
# Qwen4 additionally uses F16 (1), Q5_0 (6) and BF16 (30) tensors.
QUANT_LAYOUTS: dict[int, QuantLayout] = {
    0: QuantLayout("F32", 1, 4),
    1: QuantLayout("F16", 1, 2),
    6: QuantLayout("Q5_0", 32, 22),
    12: QuantLayout("Q4_K", 256, 144),
    14: QuantLayout("Q6_K", 256, 210),
    30: QuantLayout("BF16", 1, 2),
    39: QuantLayout("MXFP4", 32, 17),
}

# Non-string scalar types in the GGUF v3 specification.
_SCALAR_FORMATS: dict[int, str] = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}
_STRING_TYPE = 8
_ARRAY_TYPE = 9


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= int(d)
        return n

    @property
    def layout(self) -> QuantLayout:
        try:
            return QUANT_LAYOUTS[self.type_id]
        except KeyError as e:
            raise GGUFError(f"tensor {self.name!r}: unsupported GGML type {self.type_id}") from e

    @property
    def type_name(self) -> str:
        return self.layout.name

    @property
    def nbytes(self) -> int:
        layout = self.layout
        n = self.n_elements
        if n % layout.block_elements:
            raise GGUFError(
                f"tensor {self.name!r}: {n} elements not divisible by "
                f"{layout.block_elements} for {layout.name}"
            )
        return (n // layout.block_elements) * layout.block_bytes


class _Reader:
    def __init__(self, f: Any, max_bytes: int | None) -> None:
        self.f = f
        self.max_bytes = max_bytes

    def _check(self, n: int) -> None:
        if n < 0:
            raise GGUFError("negative read length")
        if self.max_bytes is not None and self.f.tell() + n > self.max_bytes:
            raise GGUFError(
                f"read would cross verified prefix: at {self.f.tell()} need {n}, "
                f"verified {self.max_bytes}"
            )

    def read(self, n: int) -> bytes:
        self._check(n)
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError(f"unexpected EOF: wanted {n} bytes, got {len(b)}")
        return b

    def skip(self, n: int) -> None:
        self._check(n)
        self.f.seek(n, os.SEEK_CUR)

    def u(self, fmt: str) -> int | float:
        size = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.read(size))[0]


def _read_string(r: _Reader) -> str:
    n = int(r.u("Q"))
    if n > 128 * 1024 * 1024:
        raise GGUFError(f"unreasonable GGUF string length {n}")
    return r.read(n).decode("utf-8", "replace")


def _skip_string_array(r: _Reader, count: int) -> dict[str, Any]:
    """Skip large tokenizer arrays while retaining their count."""
    for _ in range(count):
        n = int(r.u("Q"))
        r.skip(n)
    return {"kind": "string_array", "count": count}


def _read_value(r: _Reader, value_type: int, large_array_threshold: int) -> Any:
    if value_type == _STRING_TYPE:
        return _read_string(r)
    if value_type == _ARRAY_TYPE:
        elem_type = int(r.u("I"))
        count = int(r.u("Q"))
        if elem_type == _STRING_TYPE:
            if count > large_array_threshold:
                return _skip_string_array(r, count)
            return [_read_string(r) for _ in range(count)]
        if elem_type in _SCALAR_FORMATS:
            fmt = _SCALAR_FORMATS[elem_type]
            size = struct.calcsize("<" + fmt)
            raw = r.read(size * count)
            return list(struct.unpack("<" + fmt * count, raw))
        return [_read_value(r, elem_type, large_array_threshold) for _ in range(count)]
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise GGUFError(f"unknown GGUF value type {value_type}")
    return r.u(fmt)


@dataclass(frozen=True)
class GGUFIndex:
    path: Path
    version: int
    tensor_count: int
    metadata: dict[str, Any]
    tensors: tuple[TensorInfo, ...]
    metadata_end: int
    tensor_info_end: int
    data_offset: int
    file_size: int
    readable_prefix_bytes: int

    def get(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    @property
    def layout_total_bytes(self) -> int:
        """Data offset + aligned end of the last tensor implied by the index."""
        payload_end = max((t.offset + t.nbytes for t in self.tensors), default=0)
        return self.data_offset + payload_end

    def tensors_by_name(self, prefix: str = "") -> dict[str, TensorInfo]:
        return {t.name: t for t in self.tensors if t.name.startswith(prefix)}


def contiguous_verified_prefix(
    part_path: str | Path, chunk_size: int = 8 * 1024 * 1024
) -> tuple[int, dict[str, Any]]:
    """Return a safe contiguous byte prefix for an ollama-dl ``.part`` file.

    The ``.part.chunks`` state file is the authority: it records completed
    fixed-size chunks, which download out of order. We only trust the longest
    completed prefix starting at chunk 0. If no state file exists, the file is
    treated as a finished/plain GGUF and its whole size is readable.
    """
    p = Path(part_path)
    state = Path(str(p) + ".chunks")
    info: dict[str, Any] = {"has_chunks_state": state.exists(), "chunk_size": chunk_size}
    if not state.exists():
        info["complete_chunks"] = None
        return p.stat().st_size, info
    nums: set[int] = set()
    for line in state.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.isdigit():
            nums.add(int(line))
    contiguous = 0
    while contiguous in nums:
        contiguous += 1
    info["completed_chunks"] = len(nums)
    info["contiguous_completed_chunks"] = contiguous
    info["contiguous_bytes"] = contiguous * chunk_size
    return min(p.stat().st_size, contiguous * chunk_size), info


def read_gguf_index(
    path: str | Path,
    *,
    readable_prefix_bytes: int | None = None,
    large_array_threshold: int = 128,
) -> GGUFIndex:
    """Read a GGUF v3 header, metadata, and tensor directory.

    ``readable_prefix_bytes`` can bound reads to a verified completed prefix of
    a partial download. The parser still reports the actual file size.
    """
    p = Path(path)
    file_size = p.stat().st_size
    max_bytes = file_size if readable_prefix_bytes is None else min(file_size, readable_prefix_bytes)
    with p.open("rb") as f:
        r = _Reader(f, max_bytes)
        magic = r.read(4)
        if magic != b"GGUF":
            raise GGUFError(f"bad GGUF magic {magic!r}")
        version = int(r.u("I"))
        if version != 3:
            raise GGUFError(f"unsupported GGUF version {version} (expected 3)")
        tensor_count = int(r.u("Q"))
        kv_count = int(r.u("Q"))
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(r)
            value_type = int(r.u("I"))
            metadata[key] = _read_value(r, value_type, large_array_threshold)
        metadata_end = f.tell()
        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_string(r)
            n_dims = int(r.u("I"))
            dims = tuple(int(r.u("Q")) for _ in range(n_dims))
            type_id = int(r.u("I"))
            offset = int(r.u("Q"))
            tensors.append(TensorInfo(name=name, dims=dims, type_id=type_id, offset=offset))
        tensor_info_end = f.tell()
    alignment = int(metadata.get("general.alignment", 32) or 32)
    if alignment <= 0:
        raise GGUFError("invalid general.alignment")
    data_offset = ((tensor_info_end + alignment - 1) // alignment) * alignment
    return GGUFIndex(
        path=p,
        version=version,
        tensor_count=tensor_count,
        metadata=metadata,
        tensors=tuple(tensors),
        metadata_end=metadata_end,
        tensor_info_end=tensor_info_end,
        data_offset=data_offset,
        file_size=file_size,
        readable_prefix_bytes=max_bytes,
    )
