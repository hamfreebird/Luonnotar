#!/usr/bin/env python3
"""Smoke-read Q4_K and Q6_K tensors from a verified GGUF prefix and decode them."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_research.gguf_index import contiguous_verified_prefix, read_gguf_index
from moe_research.quant_k import Q4_K_BYTES, Q6_K_BYTES, dequantize_q4_k, dequantize_q6_k
from moe_research.streaming import RangeReader


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    path = Path(args.gguf)
    safe, _ = contiguous_verified_prefix(path)
    idx = read_gguf_index(path, readable_prefix_bytes=safe)
    results = []
    with RangeReader(path, workers=2) as reader:
        for type_id, block_bytes, name, decoder in (
            (12, Q4_K_BYTES, "Q4_K", dequantize_q4_k),
            (14, Q6_K_BYTES, "Q6_K", dequantize_q6_k),
        ):
            candidates = [t for t in idx.tensors if t.type_id == type_id and t.nbytes >= args.blocks * block_bytes]
            if not candidates:
                continue
            t = candidates[0]
            absolute = idx.data_offset + t.offset
            length = args.blocks * block_bytes
            if absolute + length > safe:
                continue
            raw = reader.read_at(absolute, length)
            x = decoder(raw)
            results.append(
                {
                    "tensor": t.name,
                    "type": name,
                    "shape": list(t.dims),
                    "absolute_offset": absolute,
                    "blocks_read": args.blocks,
                    "raw_bytes": length,
                    "decoded_elements": int(x.size),
                    "finite": bool(np.isfinite(x).all()),
                    "min": float(x.min()),
                    "max": float(x.max()),
                    "mean": float(x.mean()),
                    "std": float(x.std()),
                    "zero_fraction": float((x == 0).mean()),
                    "raw_sha256": hashlib.sha256(raw).hexdigest(),
                    "decoded_float32_sha256": hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest(),
                }
            )
    report = {
        "schema": "luonnotar-moe-static-quant-smoke-v1",
        "source": str(path),
        "read_only": True,
        "safe_prefix_bytes_at_read": safe,
        "blocks_per_tensor": args.blocks,
        "results": results,
        "note": "Decoder/storage smoke only; not a forward-pass or layer-output correctness proof.",
    }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
