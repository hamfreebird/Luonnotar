"""Create a derived LNF1 cache with a narrower FFN hidden dimension.

RESEARCH DIAGNOSTIC ONLY.  This keeps every second (or every step-th) group of
256 FFN neurons per layer, for all gate/up rows and the corresponding down
columns.  The main LNF file and original weights are never modified; write the
derived cache to a separate directory and pass it as ``cache_dir``.

Example:
    python scripts/prune_lnf_ffn.py --lnf <original>/weights.lnf \
        --out D:/Dev/.../lnf-prune50/weights.lnf --keep-groups 39
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import struct
from pathlib import Path

import numpy as np

HEADER_BYTES = 136
ENTRY_BYTES = 152
ENTRY_FMT = "<IIQQIIQQQQQQQ"
ENTRY_FIELDS = struct.Struct(ENTRY_FMT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lnf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-groups", type=int, default=39,
                    help="groups of 256 FFN neurons kept per layer out of 78")
    ap.add_argument("--step", type=int, default=0,
                    help="take groups g where g%%step==0 (default: evenly distributed)")
    ap.add_argument("--selection-json", default="",
                    help="per-layer ranked group lists (e.g. ffn-group-importance.json)")
    args = ap.parse_args()

    if not (1 <= args.keep_groups <= 78):
        raise SystemExit("keep-groups must be in 1..78")
    src_path = Path(args.lnf)
    out_path = Path(args.out)
    ns = args.keep_groups
    ranked = {}
    if args.selection_json:
        ranked = {str(k): list(v) for k, v in json.loads(Path(args.selection_json).read_text(encoding="utf-8")).items()}
    if args.step > 0:
        selected = list(range(0, 78, args.step))[:ns]
    elif ranked:
        selected = list(range(ns))  # placeholder; per-layer ranked selection overrides it
    else:
        # Evenly spread indices across 0..77, including both ends where possible.
        selected = sorted({i * 78 // ns for i in range(ns)})
        if len(selected) != ns:
            raise SystemExit("selected group count mismatch; use an explicit --step")
    if len(selected) != ns:
        raise SystemExit(f"expected {ns} groups, got {len(selected)}")
    sel = np.asarray(selected, dtype=np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(src_path, "rb") as f, open(out_path, "wb") as out:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        header = bytearray(mm[:HEADER_BYTES])
        magic, version, header_bytes, count, data_offset = struct.unpack_from("<IIIIQ", header, 0)
        if magic != 0x31464E4C or version != 1:
            raise SystemExit("unsupported LNF1 file")
        entries_raw = bytearray(mm[HEADER_BYTES:HEADER_BYTES + count * ENTRY_BYTES])
        # Keep header/directory/padding offset stable so the main loader's
        # alignment assumptions remain unchanged.
        hdr_dims = struct.unpack_from("<9I", header, 24)
        n_layer, n_embd, n_ffn, n_head, n_head_kv, head_dim, n_vocab, n_ctx_train, n_swa = hdr_dims
        new_ffn = ns * 256
        struct.pack_into("<I", header, 32, new_ffn)
        out.write(header)
        out.write(entries_raw)
        out.write(b"\0" * (data_offset - HEADER_BYTES - len(entries_raw)))

        # Decode entries and patch the FFN gate/up/down shapes as we write.
        next_off = data_offset
        changed = 0
        total = count
        for i in range(total):
            base = i * ENTRY_BYTES
            name_raw = bytes(entries_raw[base:base + 64])
            name = name_raw.split(b"\0", 1)[0].decode("utf-8", "replace")
            fields = list(ENTRY_FIELDS.unpack_from(entries_raw, base + 64))
            st, ndim, rows, cols, group_size, reserved0, src_off, cb, sb, bb, db, r1, r2 = fields
            is_gate_up = name.endswith(".ffn_gate.weight") or name.endswith(".ffn_up.weight")
            is_down = name.endswith(".ffn_down.weight")
            cur_sel = sel
            if ranked and (is_gate_up or is_down):
                layer_key = name.split(".")[1]
                if layer_key in ranked:
                    cur_sel = np.asarray(sorted(int(g) for g in ranked[layer_key][:ns]), dtype=np.int64)
                    if len(cur_sel) != ns:
                        raise SystemExit(f"ranked selection for layer {layer_key} has {len(cur_sel)} groups, expected {ns}")
            if not (is_gate_up or is_down) or st != 1:
                # Plain byte-for-byte copy of non-target tensors.
                new_off = (next_off + 255) & ~255
                out.seek(new_off)
                pos = 0
                while pos < db:
                    chunk = mm[src_off + pos:src_off + pos + min(1 << 20, db - pos)]
                    out.write(chunk)
                    pos += len(chunk)
                fields[6] = new_off
                next_off = new_off + db
            elif is_gate_up:
                old_rows, old_cols = int(rows), int(cols)
                groups = old_cols // 256
                if groups != 26 or old_rows != 19968:
                    raise SystemExit(f"unexpected gate/up shape {name}: {rows}x{cols}")
                row_code_bytes = old_cols // 2
                row_ids = (cur_sel[:, None] * 256 + np.arange(256, dtype=np.int64)[None, :]).reshape(-1)
                codes = np.frombuffer(mm, dtype=np.uint8, count=int(rows) * row_code_bytes,
                                      offset=int(src_off)).reshape(int(rows), row_code_bytes)
                new_codes = np.ascontiguousarray(codes[row_ids])
                scales = np.frombuffer(mm, dtype="<f4", count=int(rows) * groups,
                                       offset=int(src_off + cb)).reshape(int(rows), groups)
                new_scales = np.ascontiguousarray(scales[row_ids])
                biases = np.frombuffer(mm, dtype="<f4", count=int(rows) * groups,
                                       offset=int(src_off + cb + sb)).reshape(int(rows), groups)
                new_biases = np.ascontiguousarray(biases[row_ids])
                new_rows = ns * 256
                new_cb = new_rows * row_code_bytes
                new_sb = new_rows * groups * 4
                new_off = (next_off + 255) & ~255
                out.seek(new_off)
                new_codes.tofile(out)
                new_scales.astype("<f4", copy=False).tofile(out)
                new_biases.astype("<f4", copy=False).tofile(out)
                fields[2] = new_rows
                fields[3] = old_cols
                fields[6] = new_off
                fields[7] = new_cb
                fields[8] = new_sb
                fields[9] = new_sb
                fields[10] = new_cb + new_sb * 2
                next_off = new_off + fields[10]
                changed += 1
            else:
                old_rows, old_cols = int(rows), int(cols)
                groups = old_cols // 256
                if groups != 78 or old_rows != n_embd:
                    raise SystemExit(f"unexpected down shape {name}: {rows}x{cols}")
                codes = np.frombuffer(mm, dtype=np.uint8, count=int(rows) * groups * 128,
                                      offset=int(src_off)).reshape(int(rows), groups, 128)
                new_codes = np.ascontiguousarray(codes[:, cur_sel, :]).reshape(int(rows), ns * 128)
                scales = np.frombuffer(mm, dtype="<f4", count=int(rows) * groups,
                                       offset=int(src_off + cb)).reshape(int(rows), groups)
                new_scales = np.ascontiguousarray(scales[:, cur_sel])
                biases = np.frombuffer(mm, dtype="<f4", count=int(rows) * groups,
                                       offset=int(src_off + cb + sb)).reshape(int(rows), groups)
                new_biases = np.ascontiguousarray(biases[:, cur_sel])
                new_cols = ns * 256
                new_cb = int(rows) * ns * 128
                new_sb = int(rows) * ns * 4
                new_off = (next_off + 255) & ~255
                out.seek(new_off)
                new_codes.tofile(out)
                new_scales.astype("<f4", copy=False).tofile(out)
                new_biases.astype("<f4", copy=False).tofile(out)
                fields[3] = new_cols
                fields[6] = new_off
                fields[7] = new_cb
                fields[8] = new_sb
                fields[9] = new_sb
                fields[10] = new_cb + new_sb * 2
                next_off = new_off + fields[10]
                changed += 1
            ENTRY_FIELDS.pack_into(entries_raw, base + 64, *fields)
            if (i + 1) % 50 == 0 or i + 1 == total:
                print(f"[prune] entries {i+1}/{total} changed={changed} next={next_off}", flush=True)
        out.seek(HEADER_BYTES)
        out.write(entries_raw)
        out.truncate(next_off)
        out.flush()
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes), kept groups={selected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
