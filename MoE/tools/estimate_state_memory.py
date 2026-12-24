#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_research.gguf_index import contiguous_verified_prefix, read_gguf_index
from moe_research.model_layout import NemoChonkLayout
from moe_research.state_memory import estimate_state_memory


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--kv-bytes", type=float, default=2.0, help="bytes per KV/element (FP16=2, FP8=1)")
    ap.add_argument("--gdp-bytes", type=float, default=4.0, help="bytes per recurrent/conv state element (FP32=4)")
    ap.add_argument("--json-out")
    ap.add_argument("--markdown-out")
    args = ap.parse_args()
    path = Path(args.gguf)
    safe, _ = contiguous_verified_prefix(path)
    idx = read_gguf_index(path, readable_prefix_bytes=safe)
    layout = NemoChonkLayout.from_index(idx)
    rep = estimate_state_memory(layout, idx.metadata, kv_bytes_per_element=args.kv_bytes,
                                gdp_state_bytes_per_element=args.gdp_bytes)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# NemoChonk 递归/稀疏注意力状态内存估算（非实测）",
        "",
        f"假设：KV/indexer 每元素 {args.kv_bytes} 字节，GDP/卷积状态每元素 {args.gdp_bytes} 字节；形状来自真实 GGUF metadata，非实际分配/峰值。",
        "",
        f"- GDP 层：{rep['gdp_layers']}；DSA 主层：{rep['dsa_main_layers']}。",
        f"- GDP recurrent state（总）：{rep['gdp_recurrent_state_bytes_total']:,} 字节；conv state：{rep['gdp_conv_state_bytes_total']:,} 字节。",
        f"- DSA KV + indexer：{rep['dsa_kv_plus_indexer_bytes_per_token']:.0f} 字节/token（8 主 DSA 层合计）。",
        "",
        "| 上下文 | DSA KV+indexer | 估计总状态（含GDP/conv） |",
        "| ---: | ---: | ---: |",
    ]
    for ctx, v in rep["contexts"].items():
        lines.append(f"| {ctx} | {v['dsa_kv_plus_indexer_bytes']/1048576:.2f} MiB | {v['total_estimated_state_mib']:.2f} MiB |")
    lines += ["", "注意：不含 NextN 草稿状态、KV 对齐/分配器开销、运行时激活和暂存、输出 logits 缓冲等；最终预算要实测。"]
    if args.markdown_out:
        Path(args.markdown_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown_out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
