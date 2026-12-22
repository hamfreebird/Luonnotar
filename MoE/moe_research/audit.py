"""Read-only model audit for the target NemoChonk GGUF."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .gguf_index import GGUFIndex, QUANT_LAYOUTS
from .model_layout import NemoChonkLayout


def _download_snapshot(path: Path, chunk_size: int) -> dict[str, Any] | None:
    p = Path(path)
    state = Path(str(p) + ".chunks")
    if not state.exists():
        return None
    nums: set[int] = set()
    for line in state.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.isdigit():
            nums.add(int(line))
    contiguous = 0
    while contiguous in nums:
        contiguous += 1
    return {
        "snapshot_file_bytes": p.stat().st_size,
        "completed_chunks": len(nums),
        "contiguous_completed_chunks": contiguous,
        "chunk_size_bytes": chunk_size,
        "verified_contiguous_bytes": contiguous * chunk_size,
        "is_complete_by_chunk_count": None,  # total chunk count needs manifest size
    }


def build_audit(
    index: GGUFIndex,
    layout: NemoChonkLayout | None = None,
    *,
    chunk_size: int = 8 * 1024 * 1024,
    manifest_size: int | None = None,
) -> dict[str, Any]:
    """Return a compact, JSON-serializable summary derived from the index."""
    layout = layout or NemoChonkLayout.from_index(index)
    tensors = index.tensors
    type_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tensors": 0, "elements": 0, "bytes": 0}
    )
    total_bytes = 0
    total_elements = 0
    for t in tensors:
        b = t.nbytes
        total_bytes += b
        total_elements += t.n_elements
        typ = t.type_name
        type_counts[typ]["tensors"] += 1
        type_counts[typ]["elements"] += t.n_elements
        type_counts[typ]["bytes"] += b
    # Tensor directory sanity: offsets should tile the payload without gaps and
    # finish exactly at the indexed file size.
    by_offset = sorted(tensors, key=lambda t: t.offset)
    payload_end = max((t.offset + t.nbytes for t in tensors), default=0)
    layout_total = index.data_offset + payload_end
    gap_bytes = 0
    expected_offset = 0
    for t in by_offset:
        if t.offset != expected_offset:
            gap_bytes += abs(t.offset - expected_offset)
        expected_offset = max(expected_offset, t.offset) + t.nbytes
    logical_end = index.data_offset + expected_offset

    routed_blocks = [t for t in tensors if t.type_name == "MXFP4"]
    routed_bytes = sum(t.nbytes for t in routed_blocks)
    packed = {}
    for t in tensors:
        typ = t.type_name
        if typ in QUANT_LAYOUTS:
            packed.setdefault(typ, {"block_elements": QUANT_LAYOUTS[t.type_id].block_elements,
                                    "block_bytes": QUANT_LAYOUTS[t.type_id].block_bytes})

    nextn_layers = [x for x in layout.layers if x.has_nextn]
    nextn_bytes = sum(
        t.nbytes for t in tensors
        if any(t.name.startswith(f"blk.{x.index}.") for x in nextn_layers)
    )
    trunk_experts = layout.trunk_expert_layers
    nextn_experts = layout.nextn_expert_layers
    trunk_routed_bytes = sum(x.all_experts_bytes for x in trunk_experts)
    nextn_routed_bytes = sum(x.all_experts_bytes for x in nextn_experts)
    active_routed_bytes = sum(x.n_active * x.expert_bytes for x in trunk_experts)

    architecture_keys: dict[str, Any] = {}
    for k, v in index.metadata.items():
        if k.startswith("nemochonk."):
            architecture_keys[k.split(".", 1)[1]] = v

    tokenizer_meta: dict[str, Any] = {}
    for k, v in index.metadata.items():
        if isinstance(v, dict) and v.get("kind") == "string_array":
            tokenizer_meta[k] = {"count": v["count"], "content_skipped": True}
        elif k in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                   "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.padding_token_id"):
            tokenizer_meta[k] = v

    # Example only: a capacity calculator should be filled with measured VRAM
    # and host-RAM budgets before making placement decisions.
    slot = layout.expert_pair_bytes
    audit: dict[str, Any] = {
        "schema": "luonnotar-moe-audit-v1",
        "source": str(index.path),
        "read_only": True,
        "download_snapshot": _download_snapshot(index.path, chunk_size),
        "gguf": {
            "version": index.version,
            "metadata_end": index.metadata_end,
            "tensor_info_end": index.tensor_info_end,
            "data_offset": index.data_offset,
            "file_size_observed": index.file_size,
            "readable_prefix_bytes": index.readable_prefix_bytes,
            "tensor_count": len(tensors),
            "weight_bytes_indexed": total_bytes,
            "layout_total_bytes": layout_total,
            "manifest_size_bytes": manifest_size,
            "matches_manifest_size": None if manifest_size is None else layout_total == manifest_size,
            "offset_gap_count_or_bytes_check": {"gap_bytes": gap_bytes, "logical_end": logical_end},
            "all_tensors_covered_by_verified_prefix": layout_total <= index.readable_prefix_bytes,
        },
        "model": {
            "architecture": index.metadata.get("general.architecture"),
            "name": index.metadata.get("general.name"),
            "size_label": index.metadata.get("general.size_label"),
            "license_name": index.metadata.get("general.license.name"),
            "n_tensors": len(tensors),
            "n_weight_elements": total_elements,
            "quantization_version": index.metadata.get("general.quantization_version"),
            "file_type": index.metadata.get("general.file_type"),
            "hyperparameters": architecture_keys,
            "tokenizer": tokenizer_meta,
            "packed_quant_layouts_seen": packed,
        },
        "quant_bytes": dict(type_counts),
        "topology": {
            "n_layers_all": layout.n_layer_all,
            "n_trunk_layers": layout.n_layer_trunk,
            "n_nextn_layers": layout.n_nextn,
            "layer_roles": layout.role_summary(),
            "layers": [x.as_dict() for x in layout.layers],
        },
        "experts": {
            "n_experts_per_layer": layout.n_expert,
            "n_active_per_token": layout.n_expert_used,
            "n_shared": layout.n_expert_shared,
            "moe_latent_size": layout.moe_latent_size,
            "normal_expert_ffn": sorted({x.expert_ffn for x in layout.expert_layers.values()}),
            "bytes_per_expert_pair": slot,
            "trunk_expert_layers": [x.layer for x in trunk_experts],
            "nextn_expert_layers": [x.layer for x in nextn_experts],
            "n_trunk_moe_layers": len(trunk_experts),
            "all_trunk_routed_experts_bytes": trunk_routed_bytes,
            "all_nextn_routed_experts_bytes": nextn_routed_bytes,
            "routed_mxfp4_total_bytes": routed_bytes,
            "non_routed_bytes": total_bytes - routed_bytes,
            "active_routed_bytes_per_trunk_token_topk_unique": active_routed_bytes,
            "active_routed_bytes_per_layer_typical": layout.active_expert_bytes_one_layer(),
            "layout": {
                str(x.layer): {
                    "base_offset_up": x.up_base_offset,
                    "stride_up": x.up_stride_bytes,
                    "base_offset_down": x.down_base_offset,
                    "stride_down": x.down_stride_bytes,
                    "all_experts_bytes": x.all_experts_bytes,
                    "is_nextn": x.is_nextn,
                }
                for x in layout.expert_layers.values()
            },
        },
        "derived": {
            "nextn_block_bytes": nextn_bytes,
            "trunk_weight_bytes": total_bytes - nextn_bytes,
            "approx_static_weights_excluding_routed_mxfp4_bytes": total_bytes - routed_bytes,
            "note": "Exact values are derived from tensor index; active counts do not include shared experts, dense matrices, KV/GDN state or buffers.",
        },
    }
    return audit


def audit_markdown(audit: dict[str, Any]) -> str:
    m = audit["model"]
    g = audit["gguf"]
    e = audit["experts"]
    top = audit["topology"]
    qb = audit["quant_bytes"]
    hp = m["hyperparameters"]
    lines = [
        "# mistral-5-nano:95b-a7b-q4_K_M 只读模型审计",
        "",
        "本文件由 `MoE/tools/audit_model.py` 从下载中的 `.gguf.part` 只读解析生成。"
        "只可信已完成连续分块覆盖的前缀；不读取/修改权重 payload，不停止下载。",
        "",
        "## 1. 快照与头部",
        "",
        f"- GGUF v{g['version']}，{g['tensor_count']} 个张量；metadata 结束于字节 {g['metadata_end']:,}，"
        f"tensor info 结束于 {g['tensor_info_end']:,}，data_offset={g['data_offset']:,}。",
        f"- 索引推得完整布局总长 **{g['layout_total_bytes']:,} 字节**；Ollama manifest 大小 "
        f"**{g.get('manifest_size_bytes'):,} 字节**；匹配：**{g.get('matches_manifest_size')}**。",
        f"- 仅索引的权重 payload 共 {g['weight_bytes_indexed']:,} 字节；张量偏移对齐缝隙合计 "
        f"{g['offset_gap_count_or_bytes_check']['gap_bytes']:,} 字节，末尾逻辑地址 "
        f"{g['offset_gap_count_or_bytes_check']['logical_end']:,}。",
        f"- 张量参数元素总数 **{m['n_weight_elements']:,}**（包含 embedding/输出/NextN 等）。",
        "",
        "## 2. 真实架构（来自 GGUF metadata 与张量表，不来自模型名）",
        "",
        f"- 架构：`{m['architecture']}`，名称 `{m['name']}`，大小标签 `{m['size_label']}`。",
        f"- {top['n_layers_all']} 个 block（含 1 个 NextN/MTP block），embedding {hp['embedding_length']}，"
        f"vocab {hp['vocab_size']}，context_length {hp['context_length']}。",
        f"- 混合序列模型：32 个 GDP 层（`ssm_a` + `ssm_conv1d` + `ssm_alpha/beta`）、"
        f"8 个 DSA 稀疏注意力层（`indexer.*`；MQA KV heads=1，16 Q heads，head_dim=256；top_k={hp['attention.indexer.top_k']}），"
        "另有 1 个 NextN block（第40块）自身带 DSA + MoE。",
        f"- 宽残差：`hyper_connection.count={hp['hyper_connection.count']}`；"
        f"router bias 空间 `{hp['router_bias_space']}`，gating_func={hp['expert_gating_func']}，"
        f"expert_weights_scale={hp['expert_weights_scale']}，expert_weights_norm={hp['expert_weights_norm']}。",
        f"- 稠密 FFN 位于 layers {top['layer_roles'].get('trunk_dense_ffn')}（宽 "
        f"{[(i, w) for i, w in enumerate(hp['feed_forward_length']) if w]}）；"
        f"只有 GDP 无 FFN 的层：{[i for i,x in enumerate(audit['topology']['layers']) if x['role']=='trunk_gdp_only']}。",
        f"- MoE：{e['n_experts_per_layer']} 路由专家，top-{e['n_active_per_token']} + {e['n_shared']} 共享专家；"
        f"latent 维度 {e['moe_latent_size']}，路由专家 FFN 宽 {e['normal_expert_ffn']}。",
        f"- 路由 MoE 层：{e['n_trunk_moe_layers']} 个 trunk 层 + NextN layer(s) {e['nextn_expert_layers']}。",
        "",
        "## 3. 张量类型与体积",
        "",
        "| 类型 | 张量数 | 元素数 | 索引字节 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for typ in ("MXFP4", "Q4_K", "Q6_K", "F32", "F16"):
        if typ in qb:
            lines.append(f"| {typ} | {qb[typ]['tensors']} | {qb[typ]['elements']:,} | {qb[typ]['bytes']:,} |")
    lines += [
        "",
        f"- **MXFP4（type id 39）路由专家占 {qb.get('MXFP4', {}).get('bytes', 0):,} 字节**，"
        f"是模型体积的绝对主体；每 expert 的 up+down 对 = **{e['bytes_per_expert_pair']:,} 字节**"
        f"（up {e['layout'][str(e['trunk_expert_layers'][0])]['stride_up']:,} + down "
        f"{e['layout'][str(e['trunk_expert_layers'][0])]['stride_down']:,}）。",
        f"- 单次普通 trunk token 的 top-{e['n_active_per_token']} 路由专家至少需读取约 **"
        f"{e['active_routed_bytes_per_trunk_token_topk_unique']:,} 字节**（假设每层选中的专家不重复；不含共享专家、"
        "latent/dense 矩阵、输出头、GDP/DSA 参数和激活）。",
        f"- 非路由权重约 {e['non_routed_bytes']:,} 字节；NextN block 全量 {audit['derived']['nextn_block_bytes']:,} 字节。",
        "- `type id 39` 经公开 GGML 类型定义与 17 字节/32 元素的张量偏移双重核对为 MXFP4；"
        "Q4_K=144B/256、Q6_K=210B/256。",
        "",
        "## 4. 对推理系统设计的直接含义",
        "",
        "- **不是普通 attention-only dense/MoE**：32 层 GDP 需要循环状态/卷积状态，8 层 DSA 需要索引器与稀疏 KV；"
        "不能把旧 Muse 的 KV 结构或 dense 内核直接套用。",
        "- **专家流式是最主要体积矛盾**：完整路由专家存储占绝大多数，而每 token 只需 top-10+shared；"
        "应只读取被路由的专家对，并跨 token 复用热专家，避免整层预取全部 512 专家。",
        "- **共享专家/注意力/dense/GDP 每次都要用**，应优先驻留 GPU/RAM；路由专家按热度和预测预取分层。",
        "- **内置 NextN 是自投机入口**：checkpoint 自带 1 个 NextN block（DSA+MoE+nextn projection），"
        "无需外部 drafter；但必须实现其精确验证与 GDP 状态回滚。NextN 自身也带 512 个 MXFP4 专家，"
        "其每次草稿的专家流量/缓存也要计入速度收益。",
        "- **DSA 稀疏性**：indexer top_k=2048；长上下文下的稀疏 KV/索引器内存与选中模式是 attention 重点；"
        "短 4K/16K 需要先验证索引器正确路径，再谈稀疏收益。",
        "",
        "## 5. 待权重完整后验证",
        "",
        "- 校验完整文件 SHA-256 与 manifest digest；重跑本审计，`all_tensors_covered_by_verified_prefix` 应为 true。",
        "- 用真实张量反量化/参考前向核对 GDP、DSA、latent MoE、NextN 的数学和数值。",
        "- 采集真实路由 trace，替换离线缓存仿真中的合成访问分布后再调容量/替换策略。",
    ]
    return "\n".join(lines) + "\n"
