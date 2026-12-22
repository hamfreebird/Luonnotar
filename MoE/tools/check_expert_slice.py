#!/usr/bin/env python3
"""Read and decode one real routed-expert pair from a verified GGUF prefix.

This checks physical offsets, streaming range reads and MXFP4 decoding. It is a
weight/Slice smoke check, not a forward-pass correctness or speed benchmark.
"""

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
from moe_research.model_layout import NemoChonkLayout
from moe_research.quant_mxfp4 import dequantize_mxfp4
from moe_research.streaming import ExpertStreamer


def _stats(raw: bytes, name: str) -> dict:
    x = dequantize_mxfp4(raw)
    return {
        "name": name,
        "raw_bytes": len(raw),
        "blocks_mxfp4": len(raw) // 17,
        "decoded_elements": int(x.size),
        "finite": bool(np.isfinite(x).all()),
        "min": float(x.min()) if x.size else None,
        "max": float(x.max()) if x.size else None,
        "mean": float(x.mean()) if x.size else None,
        "std": float(x.std()) if x.size else None,
        "zero_fraction": float((x == 0).mean()) if x.size else None,
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "decoded_float32_sha256": hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--expert", type=int, required=True)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    path = Path(args.gguf)
    safe, _ = contiguous_verified_prefix(path)
    idx = read_gguf_index(path, readable_prefix_bytes=safe)
    layout = NemoChonkLayout.from_index(idx)
    if args.layer not in layout.expert_layers:
        print(f"layer {args.layer} has no routed experts", file=sys.stderr)
        return 2
    el = layout.expert_layers[args.layer]
    if not 0 <= args.expert < el.n_experts:
        print("expert out of range", file=sys.stderr)
        return 2
    ranges = el.expert_ranges(args.expert)
    end = max(o + n for o, n in ranges)
    if end > safe:
        print(f"expert slice [{min(o for o,_ in ranges)},{end}) is beyond verified prefix {safe}", file=sys.stderr)
        return 3
    with ExpertStreamer(layout, path, workers=2, max_inflight=4) as s:
        up, down = s.read_expert_sync(args.layer, args.expert)
    if len(up) != el.up_stride_bytes or len(down) != el.down_stride_bytes:
        raise RuntimeError("read length differs from layout stride")
    report = {
        "schema": "luonnotar-moe-expert-slice-check-v1",
        "source": str(path),
        "read_only": True,
        "safe_prefix_bytes_at_read": safe,
        "layer": args.layer,
        "expert": args.expert,
        "expert_pair_bytes": el.expert_bytes,
        "ranges": {"up": list(ranges[0]), "down": list(ranges[1])},
        "tensors": [_stats(up, "ffn_up_exps[expert]"), _stats(down, "ffn_down_exps[expert]")],
        "note": "Weights/storage smoke check only; not a forward-pass numerical validation.",
    }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
