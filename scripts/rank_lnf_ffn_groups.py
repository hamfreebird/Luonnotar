"""Rank the 78 256-neuron FFN groups of each layer by an approximate weight-norm
importance score.  Reads the original LNF1 cache read-only and writes JSON:
    {"0": [top group indices in descending importance], ...}

RESEARCH DIAGNOSTIC ONLY.
"""
from __future__ import annotations

import argparse
import json
import mmap
import struct
from pathlib import Path

import numpy as np

HEADER_BYTES = 136
ENTRY_BYTES = 152
ENTRY_FMT = "<IIQQIIQQQQQQQ"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lnf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="", help="optional comma-separated layers")
    args = ap.parse_args()
    wanted = {int(x) for x in args.layers.split(",") if x.strip()}
    with open(args.lnf, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, header_bytes, count, data_offset = struct.unpack_from("<IIIIQ", mm, 0)
        if magic != 0x31464E4C or version != 1:
            raise SystemExit("not LNF1")
        info = {}
        for i in range(count):
            base = HEADER_BYTES + i * ENTRY_BYTES
            name = mm[base:base + 64].split(b"\0", 1)[0].decode()
            vals = struct.unpack_from(ENTRY_FMT, mm, base + 64)
            info[name] = vals
        result = {}
        for layer in range(52):
            if wanted and layer not in wanted:
                continue
            def matrix_norm2(suffix: str, groups: int, rows: int) -> np.ndarray:
                vals = info[f"blk.{layer}.{suffix}.weight"]
                st, ndim, r, c, gs, res, off, cb, sb, bb, db, r1, r2 = vals
                if int(r) != rows or int(c) != groups * 256:
                    raise SystemExit(f"unexpected shape {suffix} {layer}: {r}x{c}")
                codes = np.frombuffer(mm, dtype=np.uint8, count=int(r) * groups * 128,
                                      offset=int(off)).reshape(int(r), groups, 128)
                sc = np.frombuffer(mm, dtype="<f4", count=int(r) * groups,
                                   offset=int(off + cb)).reshape(int(r), groups)
                bi = np.frombuffer(mm, dtype="<f4", count=int(r) * groups,
                                   offset=int(off + cb + sb)).reshape(int(r), groups)
                lo = (codes & 0x0F).astype(np.uint32)
                hi = (codes >> 4).astype(np.uint32)
                sq = (lo * lo + hi * hi).sum(axis=2, dtype=np.uint64)
                s1 = (lo + hi).sum(axis=2, dtype=np.uint64)
                s = sc.astype(np.float64)
                b = bi.astype(np.float64)
                # sum_i (q_i*s+b_i)^2 with q in 0..15; use per entry group stats.
                norm2 = (s * s * sq.astype(np.float64) +
                         2.0 * s * b * s1.astype(np.float64) +
                         256.0 * b * b)
                if groups == 78:
                    # down: output rows x input hidden groups
                    return norm2.sum(axis=0, dtype=np.float64)
                # gate/up: rows are hidden neurons, columns input groups
                per_row = norm2.sum(axis=1, dtype=np.float64)
                return per_row.reshape(78, 256).sum(axis=1, dtype=np.float64)
            gate = matrix_norm2("ffn_gate", 26, 19968)
            up = matrix_norm2("ffn_up", 26, 19968)
            down = matrix_norm2("ffn_down", 78, 6656)
            # contribution scale ~ norm(gate)*norm(up)*norm(down); rank by product
            score = np.maximum(gate, 0.0) * np.maximum(up, 0.0) * np.maximum(down, 0.0)
            order = np.argsort(-score).tolist()
            result[str(layer)] = [int(x) for x in order]
            print(f"[rank] layer {layer} top={order[:8]} bottom={order[-4:]}", flush=True)
    Path(args.out).write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
