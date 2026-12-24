#!/usr/bin/env python3
"""Read-only audit of the Qwen4 35B-A3B Q4_K_M GGUF.

The audit deliberately uses only the original GGUF index and metadata.  It
records the exact tensor-byte accounting and the qwen4exp hybrid topology that
the self-developed runtime must implement.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_research.gguf_index import GGUFIndex, read_gguf_index

DEFAULT_GGUF = Path(r"D:\Dev\Luonnotar\library-qwen4-35b-a3b-q4_K_M\model-daea797ee6a0.gguf")
EXPECTED_SHA256 = "daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5"


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def build_audit(idx: GGUFIndex) -> dict:
    md = idx.metadata
    arch = md.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"expected general.architecture=qwen4exp, got {arch!r}")

    type_counts: collections.Counter[str] = collections.Counter()
    type_bytes: collections.Counter[str] = collections.Counter()
    block_bytes: collections.Counter[str] = collections.Counter()
    for t in idx.tensors:
        type_counts[t.type_name] += 1
        type_bytes[t.type_name] += t.nbytes
        if t.name.startswith("blk."):
            block_bytes[t.name.split(".", 2)[1]] += t.nbytes
        else:
            block_bytes[t.name] += t.nbytes

    n_blocks = int(md["qwen4exp.block_count"])
    recurrent = list(md["qwen4exp.attention.recurrent_layers"])
    compress = list(md["qwen4exp.attention.compress_ratios"])
    if len(recurrent) != n_blocks or len(compress) != n_blocks:
        raise ValueError("per-layer metadata length does not match block_count")
    nextn = int(md.get("qwen4exp.nextn_predict_layers", 0))
    trunk_blocks = n_blocks - nextn

    names_by_block: dict[int, set[str]] = {i: set() for i in range(n_blocks)}
    for t in idx.tensors:
        if t.name.startswith("blk."):
            _, b, rest = t.name.split(".", 2)
            names_by_block[int(b)].add(rest)

    layers = []
    for i in range(n_blocks):
        names = names_by_block[i]
        layers.append(
            {
                "block": i,
                "role": "nextn" if i >= trunk_blocks else ("recurrent" if recurrent[i] else "full_attention"),
                "compress_ratio": compress[i],
                "has_ple": "ple_value.weight" in names,
                "has_experts": "ffn_gate_exps.weight" in names,
                "bytes": block_bytes[str(i)],
            }
        )

    routed_names = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
    routed_bytes = sum(t.nbytes for t in idx.tensors if any(t.name.endswith(n) for n in routed_names))
    ple_bytes = sum(t.nbytes for t in idx.tensors if t.name.startswith("per_layer_token_embd.") or ".ple_" in t.name)
    expert_blocks = [x for x in layers if x["has_experts"] and x["role"] != "nextn"]
    expert_roles = collections.Counter(x["role"] for x in layers if x["has_experts"])

    audit = {
        "file": str(idx.path),
        "file_size_bytes": idx.file_size,
        "file_size_gib": round(idx.file_size / 1024**3, 3),
        "sha256_expected": EXPECTED_SHA256,
        "gguf": {
            "version": idx.version,
            "tensor_count": idx.tensor_count,
            "data_offset": idx.data_offset,
            "layout_total_bytes": idx.layout_total_bytes,
            "layout_matches_file_size": idx.layout_total_bytes == idx.file_size,
        },
        "model": {
            "architecture": arch,
            "name": md.get("general.name"),
            "size_label": md.get("general.size_label"),
            "file_type": md.get("general.file_type"),
            "block_count": n_blocks,
            "trunk_blocks": trunk_blocks,
            "nextn_blocks": nextn,
            "embedding_length": md.get("qwen4exp.embedding_length"),
            "context_length": md.get("qwen4exp.context_length"),
            "head_count": md.get("qwen4exp.attention.head_count"),
            "head_count_kv": md.get("qwen4exp.attention.head_count_kv"),
            "key_length": md.get("qwen4exp.attention.key_length"),
            "value_length": md.get("qwen4exp.attention.value_length"),
            "indexer_head_count": md.get("qwen4exp.attention.indexer.head_count"),
            "indexer_key_length": md.get("qwen4exp.attention.indexer.key_length"),
            "indexer_top_k": md.get("qwen4exp.attention.indexer.top_k"),
            "rope_dimension_count": md.get("qwen4exp.rope.dimension_count"),
            "rope_sections": md.get("qwen4exp.rope.dimension_sections"),
            "rope_freq_base": md.get("qwen4exp.rope.freq_base"),
            "expert_count": md.get("qwen4exp.expert_count"),
            "expert_used_count": md.get("qwen4exp.expert_used_count"),
            "expert_feed_forward_length": md.get("qwen4exp.expert_feed_forward_length"),
            "expert_shared_feed_forward_length": md.get("qwen4exp.expert_shared_feed_forward_length"),
            "hyper_connection_count": md.get("qwen4exp.hyper_connection.count"),
            "hyper_connection_low_rank": md.get("qwen4exp.hyper_connection.low_rank"),
            "ssm_conv_kernel": md.get("qwen4exp.ssm.conv_kernel"),
            "ssm_inner_size": md.get("qwen4exp.ssm.inner_size"),
            "ssm_state_size": md.get("qwen4exp.ssm.state_size"),
            "ssm_time_step_rank": md.get("qwen4exp.ssm.time_step_rank"),
            "ssm_group_count": md.get("qwen4exp.ssm.group_count"),
            "ple_ngram_size": md.get("qwen4exp.ple.ngram_size"),
            "ple_heads_per_ngram": md.get("qwen4exp.ple.heads_per_ngram"),
            "ple_conv_kernel": md.get("qwen4exp.ple.conv_kernel"),
            "ple_layers": md.get("qwen4exp.ple.layers"),
            "embedding_length_per_layer_input": md.get("qwen4exp.embedding_length_per_layer_input"),
            "tokenizer_model": md.get("tokenizer.ggml.model"),
            "tokenizer_pre": md.get("tokenizer.ggml.pre"),
            "tokenizer_vocab_size": md.get("tokenizer.ggml.tokens", {}).get("count")
            if isinstance(md.get("tokenizer.ggml.tokens"), dict)
            else md.get("tokenizer.ggml.tokens_count"),
            "bos_token_id": md.get("tokenizer.ggml.bos_token_id"),
            "eos_token_id": md.get("tokenizer.ggml.eos_token_id"),
            "add_bos_token": md.get("tokenizer.ggml.add_bos_token"),
            "add_eos_token": md.get("tokenizer.ggml.add_eos_token"),
        },
        "topology": {
            "recurrent_blocks": sum(1 for x in layers if x["role"] == "recurrent"),
            "full_attention_blocks": sum(1 for x in layers if x["role"] == "full_attention"),
            "nextn_blocks": sum(1 for x in layers if x["role"] == "nextn"),
            "expert_blocks": sum(1 for x in layers if x["has_experts"]),
            "expert_block_roles": dict(expert_roles),
            "full_attention_indices": [x["block"] for x in layers if x["role"] == "full_attention"],
            "recurrent_indices": [x["block"] for x in layers if x["role"] == "recurrent"],
            "compress_ratios": compress,
            "recurrent_layers": recurrent,
            "ple_blocks": [x["block"] for x in layers if x["has_ple"]],
            "layers": layers,
        },
        "bytes": {
            "tensor_payload_total": sum(type_bytes.values()),
            "by_quant_type": dict(sorted(type_bytes.items())),
            "tensor_count_by_quant_type": dict(sorted(type_counts.items())),
            "routed_experts_total": routed_bytes,
            "ple_total": ple_bytes,
            "non_expert_total": sum(type_bytes.values()) - routed_bytes,
            "block_bytes": {k: v for k, v in block_bytes.items() if k.isdigit()},
            "top_level_bytes": {k: v for k, v in block_bytes.items() if not k.isdigit()},
        },
        "experts": {
            "expert_blocks": len(expert_blocks),
            "experts_per_block": md.get("qwen4exp.expert_count"),
            "active_per_token": md.get("qwen4exp.expert_used_count"),
            "bytes_per_block_routed": (
                round(routed_bytes / len(expert_blocks)) if expert_blocks else None
            ),
            "mean_bytes_per_expert_all_projections": (
                round(routed_bytes / (len(expert_blocks) * int(md["qwen4exp.expert_count"])))
                if expert_blocks
                else None
            ),
        },
    }
    return audit


def audit_markdown(audit: dict) -> str:
    m = audit["model"]
    g = audit["gguf"]
    topo = audit["topology"]
    b = audit["bytes"]
    e = audit["experts"]
    lines = [
        "# Qwen4 35B-A3B Q4_K_M 只读审计（2026-12-25）",
        "",
        f"- 文件：`{audit['file']}`",
        f"- 大小：**{audit['file_size_bytes']:,} 字节**（{audit['file_size_gib']} GiB）；"
        f"张量目录推算总长与文件大小一致：**{g['layout_matches_file_size']}**。",
        f"- 期望 SHA-256：`{audit['sha256_expected']}`。",
        f"- GGUF v{g['version']}，{g['tensor_count']} 张量，{m['block_count']} blocks"
        f"（{m['trunk_blocks']} 主干 + {m['nextn_blocks']} NextN）。",
        "",
        "## 真实拓扑（来自 GGUF metadata）",
        "",
        f"- 主干：**{topo['recurrent_blocks']} 个 recurrent/SSM 层 + "
        f"{topo['full_attention_blocks']} 个 full-attention 层**；"
        f"全注意力层索引：`{topo['full_attention_indices']}`。",
        f"- 末块 {m['trunk_blocks']} 是内置 NextN/MTP block；它同样带 attention/expert 张量。",
        f"- 所有 {topo['expert_blocks']} 个 block 带专家 FFN；每个 block "
        f"{m['expert_count']} 个路由专家，top-{m['expert_used_count']} + 共享专家。",
        f"- hidden={m['embedding_length']}，expert FFN={m['expert_feed_forward_length']}，"
        f"shared FFN={m['expert_shared_feed_forward_length']}。",
        f"- GQA：{m['head_count']} query heads / {m['head_count_kv']} KV heads；"
        f"key/value dim={m['key_length']}/{m['value_length']}；indexer heads={m['indexer_head_count']}、 "
        f"dim={m['indexer_key_length']}、top-k={m['indexer_top_k']}。",
        f"- 超连接（hyper-connection）：count={m['hyper_connection_count']}，low-rank={m['hyper_connection_low_rank']}。",
        f"- PLE：ngram={m['ple_ngram_size']}，heads/ngram={m['ple_heads_per_ngram']}，"
        f"conv_kernel={m['ple_conv_kernel']}，layer_input_dim={m['embedding_length_per_layer_input']}，"
        f"应用层={m['ple_layers']}，表项数={m.get('ple_table_rows')}。",
        f"- GDN/SSM：conv={m['ssm_conv_kernel']}，inner={m['ssm_inner_size']}，"
        f"state={m['ssm_state_size']}，dt_rank={m['ssm_time_step_rank']}，groups={m['ssm_group_count']}。",
        f"- RoPE：dim={m['rope_dimension_count']}，sections={m['rope_sections']}，base={m['rope_freq_base']}。",
        f"- Tokenizer：{m['tokenizer_model']}，pre={m['tokenizer_pre']}，vocab={m['tokenizer_vocab_size']}；"
        f"BOS id={m['bos_token_id']}，EOS id={m['eos_token_id']}，add_bos={m['add_bos_token']}，add_eos={m['add_eos_token']}。",
        "",
        "## 字节核算",
        "",
        f"- 张量载荷合计：{b['tensor_payload_total']:,} 字节；data_offset={g['data_offset']:,}，"
        f"总长={g['layout_total_bytes']:,}。",
        f"- 路由专家：**{b['routed_experts_total']:,} 字节**（{e['expert_blocks']} blocks，"
        f"每 block {e['bytes_per_block_routed']:,}，平均每专家三投影 {e['mean_bytes_per_expert_all_projections']:,}）。",
        f"- PLE 相关张量：**{b['ple_total']:,} 字节**（按 token 稀疏读行，不能整表常驻显存）。",
        f"- 非路由专家张量（含共享/dense/attention/embedding/PLE）：{b['non_expert_total']:,} 字节。",
        "- 量化类型分布：",
        "",
        "| 类型 | 张量数 | 字节 |",
        "| --- | ---: | ---: |",
    ]
    for k, v in b["by_quant_type"].items():
        lines.append(f"| {k} | {b['tensor_count_by_quant_type'][k]} | {v:,} |")
    lines += [
        "",
        "## 逐层角色",
        "",
        "| block | role | compress_ratio | experts | PLE |",
        "| ---: | --- | ---: | --- | --- |",
    ]
    for layer in topo["layers"]:
        lines.append(
            f"| {layer['block']} | {layer['role']} | {layer['compress_ratio']} | "
            f"{'yes' if layer['has_experts'] else 'no'} | {'yes' if layer['has_ple'] else 'no'} |"
        )
    lines += [
        "",
        "本报告只核对 GGUF 索引和字节；它不声称完成了数值/质量验证。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(DEFAULT_GGUF))
    ap.add_argument("--json-out")
    ap.add_argument("--markdown-out")
    ap.add_argument("--sha256", action="store_true", help="hash the full file (slow)")
    args = ap.parse_args()
    path = Path(args.gguf)
    idx = read_gguf_index(path)
    audit = build_audit(idx)
    audit["file_sha256"] = sha256_file(path) if args.sha256 else None
    # Record PLE row count and total from the tensor directory.
    for t in idx.tensors:
        if t.name == "per_layer_token_embd.weight":
            audit["model"]["ple_table_rows"] = t.dims[-1]
            break
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(audit_markdown(audit), encoding="utf-8")
    print(
        f"file={audit['file_size_bytes']:,} layout_match={audit['gguf']['layout_matches_file_size']} "
        f"tensors={audit['gguf']['tensor_count']} blocks={audit['model']['block_count']} "
        f"recurrent={audit['topology']['recurrent_blocks']} full_attn={audit['topology']['full_attention_blocks']} "
        f"experts={audit['topology']['expert_blocks']} routed_bytes={audit['bytes']['routed_experts_total']:,} "
        f"ple_bytes={audit['bytes']['ple_total']:,}"
    )
    if args.sha256:
        print("sha256", audit["file_sha256"], "expected", EXPECTED_SHA256,
              "match", audit["file_sha256"] == EXPECTED_SHA256)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
