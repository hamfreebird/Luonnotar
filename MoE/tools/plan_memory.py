#!/usr/bin/env python3
"""Generate reproducible conditional capacity plans from the real GGUF index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_research.capacity import expected_expert_union_size, plan_capacity
from moe_research.gguf_index import contiguous_verified_prefix, read_gguf_index
from moe_research.model_layout import NemoChonkLayout

MIB = 1024 * 1024
GIB = 1024 * MIB


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--json-out")
    ap.add_argument("--markdown-out")
    args = ap.parse_args()
    path = Path(args.gguf)
    safe, _ = contiguous_verified_prefix(path)
    idx = read_gguf_index(path, readable_prefix_bytes=safe)
    layout = NemoChonkLayout.from_index(idx)
    routed = sum(t.nbytes for t in idx.tensors if t.type_id == 39)
    nonrouted = sum(t.nbytes for t in idx.tensors if t.type_id != 39)
    # The three plans below are deliberately illustrative. None is a measured
    # peak-memory budget; only the tensor size accounting is exact.
    plans = [
        plan_capacity(
            scenario="A_optimistic_all_memory_no_runtime_reserve",
            layout=layout, routed_bytes=routed,
            vram_budget_bytes=8 * GIB, ram_budget_bytes=int(31.82 * GIB),
            static_on_gpu_bytes=nonrouted,
        ),
        plan_capacity(
            scenario="B_6500MiB_VRAM_24GiB_RAM_no_reserve_illustrative",
            layout=layout, routed_bytes=routed,
            vram_budget_bytes=6500 * MIB, ram_budget_bytes=24 * GIB,
            static_on_gpu_bytes=nonrouted,
        ),
        plan_capacity(
            scenario="C_6500MiB_VRAM_24GiB_RAM_with_illustrative_reserve",
            layout=layout, routed_bytes=routed,
            vram_budget_bytes=6500 * MIB, ram_budget_bytes=24 * GIB,
            vram_reserved_bytes=1024 * MIB, ram_reserved_bytes=4 * GIB,
            static_on_gpu_bytes=nonrouted,
        ),
    ]
    report = {
        "schema": "luonnotar-moe-capacity-plan-v1",
        "source": str(path),
        "read_only": True,
        "safe_prefix_bytes_at_read": safe,
        "measurements": "tensor sizes are exact from GGUF index; all runtime budgets/reserves are caller-visible assumptions",
        "non_routed_bytes": nonrouted,
        "routed_mxfp4_bytes": routed,
        "moe_layers_total": len(layout.expert_layers),
        "routed_experts_total": sum(x.n_experts for x in layout.expert_layers.values()),
        "active_trunk_routed_bytes_per_token": layout.active_expert_bytes_per_token_trunk,
        "plans": [p.as_dict() for p in plans],
        "uniform_routing_union_tokens": {
            str(t): round(expected_expert_union_size(t), 3) for t in (1, 4, 16, 32, 64, 128, 256)
        },
        "caution": "Scenarios B/C reserves are planning placeholders, not measurements. Actual KV/GDN/activation use must be calibrated before relying on slot counts.",
    }
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# mistral-5-nano 条件容量规划（非实测）",
        "",
        "张量大小来自真实 GGUF 索引；VRAM/RAM/预留是**调用方示例假设**，不是实测峰值。",
        "",
        f"- 路由专家（MXFP4）：{routed:,} 字节；非路由：{nonrouted:,} 字节。",
        f"- 总路由专家槽位：{report['routed_experts_total']}（每槽 {layout.expert_pair_bytes:,} 字节）。",
        f"- 单普通 trunk token 的 top-10 路由专家最小字节：{layout.active_expert_bytes_per_token_trunk:,}。",
        "",
        "| 场景 | VRAM 预算 | RAM 预算 | GPU 专家槽 | RAM 专家槽 | 总槽/总路由槽 | 至少留在 SSD 的路由字节 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in plans:
        lines.append(
            f"| {p.scenario} | {p.vram_budget_bytes/GIB:.2f} GiB | {p.ram_budget_bytes/GIB:.2f} GiB | "
            f"{p.vram_expert_slots} | {p.ram_expert_slots} | {p.total_expert_slots}/{p.total_routed_slots} "
            f"({100*p.resident_fraction_of_routed_slots:.1f}%) | {p.cold_routed_expert_bytes:,} |"
        )
    lines += [
        "",
        "均匀路由假设下每层 top-10 专家并集：",
        "",
        "| prefill token 数 | 期望并集专家数 |",
        "| ---: | ---: |",
    ]
    for t in (1, 4, 16, 32, 64, 128, 256):
        lines.append(f"| {t} | {expected_expert_union_size(t):.1f} |")
    lines += [
        "",
        "场景 C 的 1024MiB VRAM / 4GiB RAM 预留只是保守示例；真实 KV/递归状态/激活/内核暂存/OS占用需实测后再决定容量与置换策略。",
    ]
    if args.markdown_out:
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["plans"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
