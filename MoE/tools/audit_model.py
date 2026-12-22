#!/usr/bin/env python3
"""Read-only CLI: inspect the NemoChonk GGUF or its verified partial prefix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_research.audit import audit_markdown, build_audit
from moe_research.gguf_index import contiguous_verified_prefix, read_gguf_index
from moe_research.model_layout import NemoChonkLayout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help=".gguf or partially downloaded .gguf.part")
    ap.add_argument("--manifest-size", type=int, default=53_016_190_400)
    ap.add_argument("--json-out")
    ap.add_argument("--markdown-out")
    args = ap.parse_args()

    path = Path(args.gguf)
    safe, state = contiguous_verified_prefix(path)
    idx = read_gguf_index(path, readable_prefix_bytes=safe)
    layout = NemoChonkLayout.from_index(idx)
    audit = build_audit(idx, layout, manifest_size=args.manifest_size)
    snap = audit["download_snapshot"]
    if snap is not None and state.get("has_chunks_state"):
        snap["snapshot_file_bytes"] = idx.file_size
        snap["completed_chunks"] = state.get("completed_chunks")
        snap["contiguous_completed_chunks"] = state.get("contiguous_completed_chunks")
        snap["chunk_size_bytes"] = state.get("chunk_size")
        snap["verified_contiguous_bytes"] = safe
        snap["readable_prefix_policy"] = "ollama-dl completed-chunk state; contiguous chunks from index 0"
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(audit_markdown(audit), encoding="utf-8")
    # Compact console summary.
    g = audit["gguf"]; m = audit["model"]; e = audit["experts"]
    print(f"GGUF v{g['version']} tensors={g['tensor_count']} total_index={g['layout_total_bytes']:,} "
          f"manifest_match={g['matches_manifest_size']}")
    print(f"architecture={m['architecture']} blocks={audit['topology']['n_layers_all']} "
          f"roles={ {k: len(v) for k, v in audit['topology']['layer_roles'].items()} }")
    print(f"experts={e['n_experts_per_layer']} top{e['n_active_per_token']} "
          f"pair_bytes={e['bytes_per_expert_pair']:,} active_trunk_topk_bytes="
          f"{e['active_routed_bytes_per_trunk_token_topk_unique']:,}")
    print(f"mxfp4_bytes={audit['quant_bytes'].get('MXFP4', {}).get('bytes', 0):,} "
          f"non_routed_bytes={e['non_routed_bytes']:,} nextn_bytes={audit['derived']['nextn_block_bytes']:,}")
    print(f"verified_prefix={idx.readable_prefix_bytes:,} metadata_readable_ok="
          f"{idx.tensor_info_end <= idx.readable_prefix_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
